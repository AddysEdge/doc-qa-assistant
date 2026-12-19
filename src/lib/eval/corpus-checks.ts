import type { ClientBase } from "pg";
import { normalizeSpace, sharedRun, type EvalItem, type Problem } from "./dataset";

export interface CorpusChunk {
  docUrl: string;
  anchor: string;
  headingPath: string[];
  content: string;
}

/** Chunks at a gold source: the section's chunks, or a whole page's when there's no anchor. */
export function chunksAt(source: string, chunks: CorpusChunk[]): CorpusChunk[] {
  const [page, anchor] = source.split("#") as [string, string | undefined];
  return chunks.filter((c) => c.docUrl === page && (anchor === undefined || c.anchor === anchor));
}

/** Loads every chunk on the pages the items' gold sources and evidence point at. */
export async function loadSourceChunks(
  client: ClientBase,
  items: EvalItem[],
  corpus: string,
): Promise<CorpusChunk[]> {
  const pages = [...new Set(items.flatMap((i) => i.gold_sources).map((s) => s.split("#")[0]!))];
  if (pages.length === 0) return [];
  const { rows } = await client.query<CorpusChunk>(
    `SELECT doc_url AS "docUrl", anchor, heading_path AS "headingPath", content
       FROM chunks WHERE corpus = $1 AND doc_url = ANY($2::text[]) ORDER BY id`,
    [corpus, pages],
  );
  return rows;
}

/**
 * Checks the items against the pinned corpus:
 * - every gold source resolves to at least one chunk;
 * - every evidence quote appears verbatim (whitespace aside) in a chunk at its source;
 * - a question shares no run of 8 words with its gold passages (it must be paraphrased).
 * Absent terms are only screened: finding one is a warning for the reviewer, and not finding
 * any doesn't prove the docs can't answer the question. Human review decides that.
 */
export async function corpusProblems(
  client: ClientBase,
  items: EvalItem[],
  corpus = "main",
): Promise<Problem[]> {
  const problems: Problem[] = [];
  const chunks = await loadSourceChunks(client, items, corpus);
  for (const item of items) {
    const err = (message: string) => problems.push({ severity: "error", id: item.id, message });
    for (const source of item.gold_sources) {
      if (chunksAt(source, chunks).length === 0) err(`gold source matches no chunk: ${source}`);
    }
    item.evidence.forEach((e, i) => {
      const quote = normalizeSpace(e.quote);
      const found = chunksAt(e.source, chunks).some((c) =>
        normalizeSpace(c.content).includes(quote),
      );
      if (!found) err(`evidence ${i} isn't verbatim in ${e.source}: "${e.quote.slice(0, 60)}…"`);
    });
    const passages = item.gold_sources.flatMap((s) => chunksAt(s, chunks).map((c) => c.content));
    const copied = sharedRun(item.question, passages);
    // An error whatever `author` says: "human" records who submitted an item, and every item so
    // far was drafted by or with an AI that had the docs open.
    if (copied) err(`the question copies the docs ("${copied}"); paraphrase it`);
    for (const term of item.absent_terms) {
      const { rows } = await client.query<{ n: number }>(
        `SELECT count(*)::int AS n FROM chunks
          WHERE corpus = $1 AND (content ILIKE $2 OR context ILIKE $2)`,
        [corpus, `%${term.replace(/[\\%_]/g, (c) => `\\${c}`)}%`],
      );
      if (rows[0]!.n > 0) {
        problems.push({
          severity: "warning",
          id: item.id,
          message:
            `screening: absent term "${term}" occurs in ${rows[0]!.n} chunk(s); review whether ` +
            `the docs answer the question`,
        });
      }
    }
  }
  return problems;
}
