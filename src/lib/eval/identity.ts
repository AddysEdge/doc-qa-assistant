import type { ClientBase } from "pg";
import { buildUserMessage } from "../answer/prompt";
import {
  answerProtocolFor,
  MARKDOWN_PROTOCOL,
  protocolParts,
  type AnswerProtocol,
} from "../answer/protocol";
import type { ChatModel } from "../llm/chat";
import { canonicalJson, sha256, type DatasetLock, type Fixture } from "./dataset";
import type { ExperimentConfig } from "./experiments";

/** The corpus as it is now: name, size, embedding space and a digest of every chunk's content. */
export interface CorpusIdentity {
  name: string;
  chunks: number;
  embedding: string[];
  digest: string;
}

export async function corpusIdentity(client: ClientBase, corpus: string): Promise<CorpusIdentity> {
  const { rows } = await client.query<{
    chunks: number;
    embedding: string[] | null;
    digest: string | null;
  }>(
    `SELECT count(*)::int AS chunks,
            array_agg(DISTINCT embedding_model || '/' || embedding_dims) AS embedding,
            md5(string_agg(content_hash, ',' ORDER BY content_hash)) AS digest
       FROM chunks WHERE corpus = $1`,
    [corpus],
  );
  const row = rows[0]!;
  return {
    name: corpus,
    chunks: row.chunks,
    embedding: row.embedding ?? [],
    digest: row.digest ?? "",
  };
}

/**
 * The prompt as the model sees it: the protocol's system prompt plus the user-message template
 * applied to a fixed sample, so a change to either changes the hash. The markdown protocol's is
 * the identity every run before v1.25 recorded.
 */
export function promptIdentity(protocol: AnswerProtocol = MARKDOWN_PROTOCOL): string {
  const sample = buildUserMessage("Sample question?", [
    {
      id: "S1",
      chunkId: "1",
      title: "Title",
      headingPath: ["A", "B"],
      url: "https://example.invalid/#x",
      content: "Text.",
    },
  ]);
  return sha256(`${protocol.system}\n---\n${sample}`);
}

/**
 * The structured protocol's fingerprint: its prompt, schema and rendering. Null for the markdown
 * protocol, whose identity is its prompt alone, as before.
 */
export const protocolIdentity = (protocol: AnswerProtocol): string | null =>
  protocol.schema
    ? sha256(canonicalJson({ prompt: promptIdentity(protocol), ...protocolParts(protocol) }))
    : null;

export interface ModelIdentity {
  model: string;
  settings: Record<string, unknown>;
}

export const modelIdentity = (chat: ChatModel): ModelIdentity => ({
  model: chat.model,
  settings: chat.settings,
});

/** Everything that affects an eval run's answers. Repetitions differ only in `repetition`. */
export interface RunIdentity {
  kind: "answers";
  dataset: string;
  fixtures: string;
  corpus: CorpusIdentity;
  queryEmbedder: { model: string; dims: number };
  config: ExperimentConfig;
  prompt: string;
  /**
   * The structured answer protocol's fingerprint (prompt, schema, rendering). Absent under the
   * markdown protocol, so every earlier identity, and its run id, is unchanged.
   */
  protocol?: string;
  answerModel: ModelIdentity;
  repetition: number;
  /**
   * Only on the final test evaluation: the holdout (the frozen test split) and which attempt on
   * it this is. A justified rerun is a new attempt, so it gets fresh answers under a new run id.
   */
  final?: { holdout: string; attempt: number };
}

export function runIdentity(parts: {
  lock: DatasetLock;
  fixtures: Fixture[];
  corpus: CorpusIdentity;
  queryEmbedder: { model: string; dims: number };
  config: ExperimentConfig;
  answerModel: ChatModel;
  repetition: number;
  final?: RunIdentity["final"];
}): RunIdentity {
  const protocol = answerProtocolFor(parts.answerModel);
  const fingerprint = protocolIdentity(protocol);
  return {
    kind: "answers",
    dataset: parts.lock.datasetHash,
    fixtures: sha256(canonicalJson(parts.fixtures)),
    corpus: parts.corpus,
    queryEmbedder: parts.queryEmbedder,
    config: parts.config,
    prompt: promptIdentity(protocol),
    ...(fingerprint && { protocol: fingerprint }),
    answerModel: modelIdentity(parts.answerModel),
    repetition: parts.repetition,
    ...(parts.final && { final: parts.final }),
  };
}

export const identityHash = (identity: unknown) => sha256(canonicalJson(identity));
