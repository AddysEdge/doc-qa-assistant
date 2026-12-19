import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import {
  answerProtocolFor,
  decodeAnswer,
  sentencePolicyFor,
  UNITS2_PROTOCOL,
  UNITS3_PROTOCOL,
  UNITS_PROTOCOL,
} from "../../src/lib/answer/protocol";
import { PG18_KEYWORD_SOURCE, PG18_KEYWORDS } from "../../src/lib/citations/pg18-keywords";
import { checkCitations, citedSentences, splitSentences } from "../../src/lib/citations/validate";
import { readAppConfig } from "../../src/lib/config";
import type { EvalItem } from "../../src/lib/eval/dataset";
import { promptIdentity, protocolIdentity } from "../../src/lib/eval/identity";
import { judgeInputFor } from "../../src/lib/eval/judge";

const v1 = (text: string) => splitSentences(text, "sentences-1");
const v3 = (text: string) => splitSentences(text, "sentences-3");

describe("the PostgreSQL 18 key word source", () => {
  const words = PG18_KEYWORDS.map(([word]) => word);

  it("is pinned to one official page and its checksums", () => {
    expect(PG18_KEYWORD_SOURCE).toMatchObject({
      url: "https://www.postgresql.org/docs/18/sql-keywords-appendix.html",
      documentation: "PostgreSQL 18.7 Documentation",
      pageSha256: "063266453d808260ce2ce5521899b036920492dbac66976e1ae20e447cc318c3",
      tableRows: 844,
      keywords: 494,
    });
    expect(words).toHaveLength(PG18_KEYWORD_SOURCE.keywords);
    expect(createHash("sha256").update(words.join("\n")).digest("hex")).toBe(
      PG18_KEYWORD_SOURCE.listSha256,
    );
  });

  it("holds only words PostgreSQL itself classifies, not SQL-standard-only ones", () => {
    for (const [, postgresql] of PG18_KEYWORDS) expect(postgresql).toMatch(/reserved/);
    for (const w of ["GENERATED", "AS", "GRANT", "TO", "DETACH", "PARTITION", "IDENTITY"])
      expect(words).toContain(w);
    // ABS and A are SQL-standard key words only; PUBLIC is a role name, not a key word.
    for (const w of ["ABS", "A", "PUBLIC", "THIS", "IT"]) expect(words).not.toContain(w);
  });
});

describe("sentences-3: joins only with key word runs on both sides", () => {
  it("keeps synopsis placeholders inside one sentence", () => {
    for (const text of [
      "An identity column is created with GENERATED ... AS IDENTITY in CREATE TABLE.",
      "Create each partition with CREATE TABLE ... PARTITION OF, giving monthly bounds.",
      "Detach it with ALTER TABLE ... DETACH PARTITION.",
      "Handle duplicates with INSERT ... ON CONFLICT DO NOTHING.",
    ]) {
      expect(v1(text)).toHaveLength(2);
      expect(v3(text)).toEqual([text]);
    }
  });

  it("doesn't join on a non-key word, even a common SQL one such as PUBLIC", () => {
    expect(v3("Every role can read it through the GRANT ... TO PUBLIC form.")).toHaveLength(2);
    expect(v3("Use GRANT ... TO EVERYONE for that.")).toHaveLength(2);
  });

  it("doesn't take a pair of key words as proof of SQL: uppercase prose still splits", () => {
    expect(v3("THIS IS ALL ... THEN IT FAILED.")).toHaveLength(2);
    expect(v3("The answer is YES ... NO further steps are needed.")).toHaveLength(2);
    expect(v3("This IS ... NOT what you want.")).toHaveLength(2);
    expect(v3("IMPORTANT ... DO NOT DROP THE TABLE.")).toHaveLength(2);
    expect(v3("Select ... From the table.")).toHaveLength(2);
  });

  it("doesn't join long all-caps runs", () => {
    // More than four all-caps words on either side is more likely prose than a synopsis.
    expect(v3("Use CREATE UNIQUE INDEX CONCURRENTLY IF ... NOT EXISTS here.")).toHaveLength(2);
    expect(v3("Use GRANT ... TO ALL TABLES IN SCHEMA NOW.")).toHaveLength(2);
    expect(v3("Use ALTER TABLE .... DETACH PARTITION.")).toHaveLength(2);
  });

  it("still splits a real sentence boundary after a placeholder", () => {
    expect(v3("Use ALTER TABLE ... DETACH PARTITION. Then drop the old table.")).toEqual([
      "Use ALTER TABLE ... DETACH PARTITION.",
      "Then drop the old table.",
    ]);
  });

  it("never puts two commands' sentences into one", () => {
    const pieces = v3("Run CREATE INDEX ... ON t. Then run DROP INDEX ... CASCADE.");
    expect(pieces.length).toBeGreaterThanOrEqual(2);
    expect(pieces.some((p) => p.includes("CREATE INDEX") && p.includes("DROP INDEX"))).toBe(false);
  });

  it("can't hide an unsupported claim after a placeholder", () => {
    const text = "Use ALTER TABLE ... DETACH PARTITION ALL BACKUPS ARE DELETED [S1].";
    expect(checkCitations(text, ["S1"], "sentences-3")).toMatchObject({
      ok: false,
      failures: ["uncited_sentences"],
    });
    const reply = JSON.stringify({
      kind: "answer",
      units: [
        {
          sentence: "Use ALTER TABLE ... DETACH PARTITION ALL BACKUPS ARE DELETED.",
          sources: ["S1"],
        },
      ],
    });
    expect(decodeAnswer(reply, ["S1"], "sentences-3")).toMatchObject({
      ok: false,
      problems: [{ code: "multiple_sentences" }],
    });
  });

  it("keeps a joined sentence whole, so every claim in it needs its citation and goes to the judge", () => {
    const text = "Change it with ALTER TABLE ... SET DATA TYPE text [S1].";
    expect(citedSentences(text, "sentences-3")).toEqual([{ text, ids: ["S1"] }]);
    expect(checkCitations(text.replace(" [S1]", ""), ["S1"], "sentences-3").failures).toEqual([
      "uncited_sentences",
    ]);
  });

  it("splits exactly as sentences-1 wherever there's no bare ellipsis", () => {
    for (const text of [
      "One. Two! Three? Four.",
      "Use it [S1]. Then this [S2]. And `SET x = 1. Then RESET x` stays.",
      'She said "stop." He stopped.',
      "Values (e.g. 1, 2) work. So do others (i.e. 3).",
    ])
      expect(v3(text)).toEqual(v1(text));
  });
});

describe("answer-units-3's identity", () => {
  it("is new, and leaves answer-units-1 and answer-units-2 as they were", () => {
    expect(protocolIdentity(UNITS_PROTOCOL)).toBe(
      "e3141ed249b51b208f419e1cb8a86197b4ea44fd22f3e396b0101485f7fff3d5",
    );
    expect(protocolIdentity(UNITS2_PROTOCOL)).toBe(
      "23cd99c72454572230b8e4035e1de45e6b70917e4d449450f166090435d27021",
    );
    const units3 = protocolIdentity(UNITS3_PROTOCOL);
    expect(units3).not.toBe(protocolIdentity(UNITS_PROTOCOL));
    expect(units3).not.toBe(protocolIdentity(UNITS2_PROTOCOL));
    expect(promptIdentity(UNITS3_PROTOCOL)).toBe(promptIdentity(UNITS_PROTOCOL));
  });

  it("is used only when opted into, and its outcomes are read under sentences-3", () => {
    expect(answerProtocolFor({ structuredOutput: true })).toBe(UNITS_PROTOCOL);
    expect(answerProtocolFor({ structuredOutput: true, answerProtocol: "answer-units-3" })).toBe(
      UNITS3_PROTOCOL,
    );
    expect(sentencePolicyFor("answer-units-3")).toBe("sentences-3");
    const env = {
      DATABASE_URL: "postgres://x",
      VOYAGE_API_KEY: "v",
      EMBED_MODEL: "voyage-4",
      ANSWER_PROVIDER: "anthropic",
      ANTHROPIC_API_KEY: "a",
      ANSWER_BUDGET_NAME: "claude-trial",
    };
    expect(readAppConfig(env).answerProtocol).toBe("answer-units-1");
    expect(readAppConfig({ ...env, ANSWER_PROTOCOL: "answer-units-3" }).answerProtocol).toBe(
      "answer-units-3",
    );
  });

  it("builds a candidate's judge input under its own policy", () => {
    const item = {
      question: "How do I detach a partition?",
      expected_key_points: ["k"],
    } as EvalItem;
    const text = "Detach it with ALTER TABLE ... DETACH PARTITION [S1].";
    const outcome = (protocol: string) =>
      ({
        text,
        sources: [{ id: "S1", content: "Partitions." }],
        structured: { protocol, providerText: "", problems: [] },
      }) as unknown as AnswerOutcome;
    const rubric = { context: "sentences" } as const;
    expect(judgeInputFor(item, outcome("answer-units-1"), rubric).sentences).toHaveLength(2);
    expect(judgeInputFor(item, outcome("answer-units-3"), rubric).sentences).toHaveLength(1);
  });
});
