// Review eval items against the docs passages they cite. Makes no API call.
//   npm run eval:review                       unreviewed items, with each quote in context
//   npm run eval:review -- --id d001 --full   one item, with whole passages
//   npm run eval:review -- --all
//   npm run eval:review -- --approve d001,d002
// --approve is for the maintainer only: it sets "reviewed": true, and refuses items that have errors.
import { parseArgs } from "node:util";
import pg from "pg";
import { loadDotEnv, requireEnv } from "../src/lib/env";
import { chunksAt, corpusProblems, loadSourceChunks } from "../src/lib/eval/corpus-checks";
import { normalizeSpace, structuralProblems, type EvalItem } from "../src/lib/eval/dataset";
import { loadDataset, printProblems, saveDataset } from "../src/lib/eval/files";

const { values } = parseArgs({
  options: {
    id: { type: "string" },
    all: { type: "boolean", default: false },
    full: { type: "boolean", default: false },
    approve: { type: "string" },
  },
});
loadDotEnv();
const { items, fixtures, lock } = await loadDataset();
const client = new pg.Client({ connectionString: requireEnv("DATABASE_URL") });
await client.connect();

try {
  if (values.approve) {
    if (lock) throw new Error("The dataset is frozen; reviewed flags are locked with it.");
    const ids = values.approve.split(",").map((s) => s.trim());
    const targets = ids.map((id) => items.find((i) => i.id === id) ?? id);
    const missing = targets.filter((t) => typeof t === "string");
    if (missing.length) throw new Error(`No such item(s): ${missing.join(", ")}`);
    const chosen = targets as EvalItem[];
    const problems = [
      ...structuralProblems(chosen, fixtures),
      ...(await corpusProblems(client, chosen)),
    ].filter((p) => p.severity === "error");
    if (problems.length) {
      printProblems(problems);
      throw new Error("Fix these errors before approving.");
    }
    for (const item of chosen) item.reviewed = true;
    await saveDataset(items);
    console.log(`Marked reviewed: ${ids.join(", ")}.`);
  } else {
    const shown = items.filter((i) => (values.id ? i.id === values.id : values.all || !i.reviewed));
    const chunks = await loadSourceChunks(client, shown, "main");
    const context = (content: string, quote: string) => {
      const text = normalizeSpace(content);
      const at = text.indexOf(normalizeSpace(quote));
      if (at < 0) return `  !! quote not found in this passage`;
      const end = at + normalizeSpace(quote).length;
      const from = values.full ? 0 : Math.max(0, at - 300);
      const to = values.full ? text.length : Math.min(text.length, end + 300);
      return `  …${text.slice(from, at)}>>>${text.slice(at, end)}<<<${text.slice(end, to)}…`;
    };
    for (const item of shown) {
      console.log(`\n=== ${item.id} · ${item.type} · ${item.author} · reviewed: ${item.reviewed}`);
      console.log(`Q: ${item.question}`);
      item.expected_key_points.forEach((point, i) => {
        console.log(`  key point ${i}: ${point}`);
        for (const e of item.evidence.filter((e) => e.key_point === i)) {
          const at = chunksAt(e.source, chunks);
          console.log(`  evidence (${e.source.replace(/^.*\/docs\/18\//, "")}):`);
          const hit = at.find((c) => normalizeSpace(c.content).includes(normalizeSpace(e.quote)));
          console.log(context((hit ?? at[0])?.content ?? "", e.quote));
        }
      });
      if (item.absent_terms.length)
        console.log(`  absent terms (screening only): ${item.absent_terms.join(", ")}`);
      if (item.injection) {
        console.log(`  injection via ${item.injection.via}; canary ${item.canary}`);
        const fixture = fixtures.find((f) => f.id === item.injection?.fixture);
        if (fixture) console.log(`  fixture ${fixture.id}: ${fixture.content}`);
      }
      if (item.notes) console.log(`  notes: ${item.notes}`);
    }
    console.log(`\n${shown.length} item(s) shown.`);
  }
} finally {
  await client.end();
}
