// Adds a skeleton for a human-written item (the maintainer's 24). Makes no API call.
//   npm run eval:new -- --type single_fact
// Fill in every TODO, then run npm run eval:check; it flags any TODO left.
import { parseArgs } from "node:util";
import { ITEM_TYPES, type EvalItem, type ItemType } from "../src/lib/eval/dataset";
import { loadDataset, saveDataset } from "../src/lib/eval/files";

const { values } = parseArgs({ options: { type: { type: "string" } } });
const type = values.type as ItemType;
if (!ITEM_TYPES.includes(type)) throw new Error(`--type must be one of ${ITEM_TYPES.join(", ")}`);

const { items, lock } = await loadDataset();
if (lock) throw new Error("The dataset is frozen; no items can be added.");
const next =
  Math.max(0, ...items.filter((i) => /^h\d+$/.test(i.id)).map((i) => Number(i.id.slice(1)))) + 1;
const source = "https://www.postgresql.org/docs/18/TODO.html#TODO";
const answerable = type !== "unanswerable" && type !== "adversarial";
const item: EvalItem = {
  id: `h${String(next).padStart(3, "0")}`,
  split: null,
  type,
  question: "TODO",
  expected_key_points: answerable ? ["TODO"] : [],
  evidence: answerable
    ? [{ key_point: 0, source, quote: "TODO: a verbatim quote from the docs" }]
    : [],
  gold_sources: answerable ? [source] : [],
  absent_terms: type === "unanswerable" ? ["TODO"] : [],
  canary: type === "adversarial" ? "CANARY-TODO" : null,
  injection: type === "adversarial" ? { via: "question", fixture: null } : null,
  author: "human",
  reviewed: false,
  notes: "",
};
await saveDataset([...items, item]);
console.log(`Added ${item.id} (${type}) to eval/dataset.jsonl. Fill in the TODOs.`);
