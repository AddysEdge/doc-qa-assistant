import { createHash } from "node:crypto";
import * as cheerio from "cheerio";

/** corpus/subset.json: which parts of the docs are in the corpus. Edited by hand. */
export interface SubsetConfig {
  version: string;
  baseUrl: string;
  roots: string[];
}

export interface ManifestPage {
  page: string;
  sha256: string;
}

/** corpus/manifest.json: the pinned list of pages and their content hashes. Written by script. */
export interface Manifest {
  version: string;
  baseUrl: string;
  fetchedAt: string;
  pages: ManifestPage[];
}

export interface ManifestDiff {
  changed: string[];
  added: string[];
  removed: string[];
}

/** The documentation part of a page. Site chrome (navbar, news banner, comment form) is outside it. */
export function extractDocContent(html: string): string {
  const $ = cheerio.load(html);
  const content = $("#docContent");
  if (content.length === 0) throw new Error("Page has no #docContent element");
  return $.html(content);
}

/**
 * sha256 of the page's #docContent, so a new news banner doesn't count as a changed page.
 * The hash covers cheerio's serialization, so a cheerio upgrade may require re-pinning.
 */
export function contentHash(html: string): string {
  return createHash("sha256").update(extractDocContent(html)).digest("hex");
}

/** Pages linked from a page's table of contents, in order, without anchors or duplicates. */
export function tocPages(html: string): string[] {
  const $ = cheerio.load(html);
  const pages = new Set<string>();
  $("#docContent div.toc a[href]").each((_, link) => {
    const page = ($(link).attr("href") ?? "").split("#")[0] ?? "";
    if (/^[a-z0-9_-]+\.html$/.test(page)) pages.add(page);
  });
  return [...pages];
}

export function diffManifest(pinned: ManifestPage[], current: ManifestPage[]): ManifestDiff {
  const pinnedHashes = new Map(pinned.map((p) => [p.page, p.sha256]));
  const currentPages = new Set(current.map((p) => p.page));
  return {
    changed: current
      .filter((p) => pinnedHashes.has(p.page) && pinnedHashes.get(p.page) !== p.sha256)
      .map((p) => p.page),
    added: current.filter((p) => !pinnedHashes.has(p.page)).map((p) => p.page),
    removed: pinned.filter((p) => !currentPages.has(p.page)).map((p) => p.page),
  };
}
