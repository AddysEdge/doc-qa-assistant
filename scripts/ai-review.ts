// Offline AI annotations, separate from human rounds. No database, secrets or provider client.
import { execFileSync } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import { format, resolveConfig } from "prettier";
import {
  aiReviewPacket,
  compareAiReview,
  type AiAnnotation,
  type AiReviewPacket,
  type AiVerdict,
} from "../src/lib/eval/ai-review";
import { canonicalJson, sha256 } from "../src/lib/eval/dataset";
import type { LabelPacket } from "../src/lib/eval/labels";

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: { id: { type: "string" }, round: { type: "string" } },
});
const id = values.id;
if (!id || !/^[a-z0-9][a-z0-9-]{0,79}$/.test(id))
  throw new Error("Use --id <lowercase letters, numbers and hyphens>");
const dir = path.join("eval/ai-reviews", id);
const inputsFile = path.join(dir, "inputs.json");
const annotationsFile = path.join(dir, "annotations.jsonl");
const git = (...args: string[]) =>
  execFileSync("git", args, { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
const committed = (file: string) => {
  const rel = file.split(path.sep).join("/");
  if (git("status", "--porcelain", "--", rel) || !git("ls-files", "--", rel))
    throw new Error(`Commit ${rel} unchanged before comparison`);
  return git("log", "-1", "--format=%H", "--", rel);
};
const read = (file: string) => readFile(file, "utf8");
const json = async (value: unknown) =>
  format(JSON.stringify(value), {
    ...(await resolveConfig(path.resolve(inputsFile))),
    parser: "json",
  });

if (positionals[0] === "prepare") {
  const round = Number(values.round);
  if (!Number.isSafeInteger(round) || round < 1) throw new Error("Use --round <positive integer>");
  const file = `eval/labels/round-${round}/packet.json`;
  committed(file);
  const text = await read(file);
  const packet = aiReviewPacket(JSON.parse(text) as LabelPacket, sha256(text), {
    agent: "Codex",
    model: "Exact runtime model identifier is not exposed to this session",
  });
  await mkdir(path.dirname(dir), { recursive: true });
  await mkdir(dir, { recursive: false });
  await writeFile(inputsFile, await json(packet), { flag: "wx" });
  console.log(
    `Prepared ${packet.tasks.length} AI review tasks; no verdicts or calibration identities exported.`,
  );
} else if (positionals[0] === "compare") {
  // Both annotations and their inputs must be committed BEFORE any verdict is read.
  const inputsCommit = committed(inputsFile);
  const annotationsCommit = committed(annotationsFile);
  const packet = JSON.parse(await read(inputsFile)) as AiReviewPacket;
  const annotationsText = await read(annotationsFile);
  const annotations = annotationsText
    .trim()
    .split(/\r?\n/)
    .map((l) => JSON.parse(l) as AiAnnotation);
  const sourceFile = `eval/labels/round-${packet.source.round}/packet.json`;
  const sourcePacketText = await read(sourceFile);
  if (sha256(sourcePacketText) !== packet.source.packetSha256)
    throw new Error("Source packet changed after AI review preparation");
  const expectedPacket = aiReviewPacket(
    JSON.parse(sourcePacketText) as LabelPacket,
    packet.source.packetSha256,
    packet.reviewer,
    new Date(packet.createdAt),
  );
  if (canonicalJson(packet) !== canonicalJson(expectedPacket))
    throw new Error("Review inputs differ from the exact source packet projection");
  const agreementFile = `eval/labels/round-${packet.source.round}/agreement.json`;
  committed(agreementFile);
  const sourceText = await read(agreementFile);
  const source = JSON.parse(sourceText) as {
    judgeId: string;
    runId: string;
    rubric: string;
    packetSha256: string;
    verdicts: AiVerdict[];
  };
  if (
    source.judgeId !== packet.source.judgeId ||
    source.runId !== packet.source.runId ||
    source.rubric !== packet.source.rubric ||
    source.packetSha256 !== packet.source.packetSha256
  )
    throw new Error("Agreement record belongs to another packet, run or judge");
  const report = {
    schema: "ai-review-comparison-1",
    createdAt: new Date().toISOString(),
    ...compareAiReview(packet, annotations, source.verdicts),
    inputsCommit,
    inputsSha256: sha256(await read(inputsFile)),
    annotationsCommit,
    annotationsSha256: sha256(annotationsText),
    sourceAgreement: { file: agreementFile, sha256: sha256(sourceText) },
    projectProviderCalls: { generation: 0, tokenCount: 0, embedding: 0 },
    additionalProjectProviderSpendUsd: 0,
    limitation:
      "AI-to-AI agreement on an existing development packet, not independent human validation or a held-out accuracy estimate. Session/subscription costs are not measured here. Human rounds and downstream validation gates remain unchanged.",
  };
  const percent = (n: number | null) => (n === null ? "undefined" : `${(n * 100).toFixed(1)}%`);
  const markdown = [
    "# Supplemental AI review",
    "",
    report.limitation,
    "",
    "| Decisions | n | Agreement | Kappa | AI reviewer no | Sonnet no |",
    "| --- | ---: | ---: | ---: | ---: | ---: |",
    ...(
      [
        ["Key points", report.keyPoints],
        ["Sentences", report.sentences],
        ["Pooled", report.pooled],
      ] as const
    ).map(
      ([name, s]) =>
        `| ${name} | ${s.n} | ${percent(s.agreement)} | ${s.kappa?.toFixed(3) ?? "undefined"} | ${s.reviewerNo} | ${s.judgeNo} |`,
    ),
    "",
    `Annotations committed at \`${annotationsCommit}\` before comparison.`,
    `Disagreements: ${report.disagreements.length}. No provider calls were made.`,
    "",
    "Human validation: incomplete. Qualifies for selection: false. M4 is not accepted.",
    "",
  ].join("\n");
  const formattedMarkdown = await format(markdown, {
    ...(await resolveConfig(path.resolve(inputsFile))),
    parser: "markdown",
  });
  await writeFile(path.join(dir, "comparison.json"), await json(report), { flag: "wx" });
  await writeFile(path.join(dir, "comparison.md"), formattedMarkdown, { flag: "wx" });
  console.log(formattedMarkdown);
} else {
  throw new Error("Use prepare --round N --id ID, or compare --id ID");
}
