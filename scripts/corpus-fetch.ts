// Downloads the pages listed by corpus/subset.json into data/raw/<version>/ and pins them in
// corpus/manifest.json. With a manifest present, it only downloads missing pages and fails if
// they differ from the pinned hashes. --update re-downloads everything and re-pins.
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import {
  contentHash,
  diffManifest,
  tocPages,
  type Manifest,
  type ManifestPage,
  type SubsetConfig,
} from "../src/lib/ingest/fetch";

const USER_AGENT = "doc-qa-assistant/0.1 (student project; github.com/AddysEdge)";
const DELAY_MS = 300; // one request at a time, with a pause, to be polite to postgresql.org
const MANIFEST_PATH = "corpus/manifest.json";

const { values } = parseArgs({ options: { update: { type: "boolean", default: false } } });
const subset = JSON.parse(await readFile("corpus/subset.json", "utf8")) as SubsetConfig;
const rawDir = path.join("data", "raw", subset.version);
await mkdir(rawDir, { recursive: true });

const pinned = await readFile(MANIFEST_PATH, "utf8")
  .then((text) => JSON.parse(text) as Manifest)
  .catch(() => undefined);
const pinnedHashes = new Map(pinned?.pages.map((p) => [p.page, p.sha256]));
let downloads = 0;

async function getPage(page: string): Promise<string> {
  const file = path.join(rawDir, page);
  if (!values.update) {
    const cached = await readFile(file, "utf8").catch(() => undefined);
    const expected = pinnedHashes.get(page);
    if (cached !== undefined && (expected === undefined || contentHash(cached) === expected)) {
      return cached;
    }
  }
  await new Promise((resolve) => setTimeout(resolve, DELAY_MS));
  const response = await fetch(new URL(page, subset.baseUrl), {
    headers: { "User-Agent": USER_AGENT },
  });
  if (!response.ok) throw new Error(`GET ${page} returned ${response.status}`);
  const html = await response.text();
  await writeFile(file, html);
  downloads++;
  return html;
}

// Each root page's table of contents lists the pages under it.
const pages: string[] = [];
for (const root of subset.roots) {
  for (const page of [root, ...tocPages(await getPage(root))]) {
    if (!pages.includes(page)) pages.push(page);
  }
}

const current: ManifestPage[] = [];
for (const [i, page] of pages.entries()) {
  current.push({ page, sha256: contentHash(await getPage(page)) });
  if ((i + 1) % 50 === 0) console.log(`${i + 1}/${pages.length} pages`);
}

if (pinned && !values.update) {
  const diff = diffManifest(pinned.pages, current);
  const problems = diff.changed.length + diff.added.length + diff.removed.length;
  if (problems > 0) {
    console.error("Pages differ from corpus/manifest.json:", JSON.stringify(diff, null, 2));
    console.error("Review the change, then rerun with --update to re-pin.");
    process.exit(1);
  }
  console.log(`${current.length} pages match the manifest (${downloads} downloaded).`);
} else {
  const manifest: Manifest = {
    version: subset.version,
    baseUrl: subset.baseUrl,
    fetchedAt: new Date().toISOString(),
    pages: current,
  };
  await writeFile(MANIFEST_PATH, JSON.stringify(manifest, null, 2) + "\n");
  console.log(`Pinned ${current.length} pages in ${MANIFEST_PATH} (${downloads} downloaded).`);
}
