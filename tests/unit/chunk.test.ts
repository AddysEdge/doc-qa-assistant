import { countTokens } from "gpt-tokenizer/encoding/o200k_base";
import { describe, expect, it } from "vitest";
import { chunkSection, embeddingText } from "../../src/lib/ingest/chunk";
import { parsePage, type Section } from "../../src/lib/ingest/parse";
import { fixturePage } from "../helpers/fixtures";

function section(blocks: Section["blocks"]): Section {
  return { page: "p.html", anchor: "A", title: "Title", headingPath: ["Title", "Sub"], blocks };
}

// 120 distinct sentences, roughly 10 tokens each.
const longText = Array.from(
  { length: 120 },
  (_, i) => `Sentence number ${i} explains one more detail here.`,
).join(" ");

describe("chunkSection", () => {
  it("keeps a short section as one chunk with the heading line in front", () => {
    const [chunk, ...rest] = chunkSection(section([{ kind: "text", text: "Short body." }]));
    expect(rest).toEqual([]);
    expect(chunk?.context).toBe("Title > Sub");
    expect(embeddingText(chunk!)).toBe("Title > Sub\n\nShort body.");
    expect(chunk?.tokenCount).toBe(countTokens("Title > Sub\n\nShort body."));
  });

  it("splits a long section into chunks within the token limit", () => {
    const chunks = chunkSection(section([{ kind: "text", text: longText }]), {
      maxTokens: 200,
      overlapRatio: 0.15,
    });
    expect(chunks.length).toBeGreaterThan(3);
    for (const c of chunks) {
      expect(c.tokenCount).toBeLessThanOrEqual(200);
      expect(c.tokenCount).toBe(countTokens(embeddingText(c)));
    }
  });

  it("repeats about 15% of each chunk at the start of the next", () => {
    const chunks = chunkSection(section([{ kind: "text", text: longText }]), {
      maxTokens: 200,
      overlapRatio: 0.15,
    });
    for (let i = 1; i < chunks.length; i++) {
      const previous = chunks[i - 1]!.content;
      const firstSentence = chunks[i]!.content.split(/(?<=\.) /)[0]!;
      expect(previous).toContain(firstSentence);
      const shared = countTokens(previous.slice(previous.indexOf(firstSentence)));
      expect(shared).toBeGreaterThan(0);
      expect(shared).toBeLessThanOrEqual(0.15 * 200 + 5);
    }
  });

  it("splits an oversized code block into fenced pieces", () => {
    const code = Array.from({ length: 200 }, (_, i) => `SELECT ${i} AS value_${i};`).join("\n");
    const chunks = chunkSection(section([{ kind: "code", text: code }]), {
      maxTokens: 200,
      overlapRatio: 0,
    });
    expect(chunks.length).toBeGreaterThan(1);
    for (const c of chunks) {
      expect(c.content.startsWith("```\n")).toBe(true);
      expect(c.content.endsWith("\n```")).toBe(true);
    }
    const lines = chunks.flatMap((c) =>
      c.content.split("\n").filter((l) => l.startsWith("SELECT")),
    );
    expect(lines).toEqual(code.split("\n"));
  });

  it("hard-splits a single sentence longer than the limit without losing text", () => {
    const word = "pg_stat_activity ".repeat(400).trim();
    const chunks = chunkSection(section([{ kind: "text", text: word }]), {
      maxTokens: 200,
      overlapRatio: 0,
    });
    expect(chunks.length).toBeGreaterThan(1);
    expect(chunks.map((c) => c.content).join("")).toBe(word);
  });

  it("never mixes two sections", () => {
    const sections = parsePage("sql-createindex.html", fixturePage("sql-createindex.html").html);
    for (const s of sections) {
      for (const c of chunkSection(s)) {
        expect(c.anchor).toBe(s.anchor);
        expect(c.tokenCount).toBeLessThanOrEqual(800);
      }
    }
  });

  it("is deterministic", () => {
    const s = section([{ kind: "text", text: longText }]);
    expect(chunkSection(s)).toEqual(chunkSection(s));
  });
});
