// A paid gate run's accounting, on the test database with no provider: the CI ledger's receipt
// (scripts/gate-run.ts), the credit check before a repetition, and the project ledger's mirror
// (src/lib/cost/ci-mirror.ts), which holds each repetition's full cap until the receipt settles it.
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { reserveMirror, settleMirror } from "../../src/lib/cost/ci-mirror";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import type { GateReceipt } from "../../src/lib/eval/gate-run";

const SHA = "c".repeat(40);
let pool: pg.Pool;
const dir = mkdtempSync(path.join(tmpdir(), "gate-receipt-"));

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 4 });
  const { rows } = await pool.query<{ db: string }>("SELECT current_database() AS db");
  if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
  await pool.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  const client = await pool.connect();
  try {
    await runMigrations(client, path.resolve("db/migrations"));
  } finally {
    client.release();
  }
});

afterAll(async () => {
  await pool?.end();
});

const gateRun = (...args: string[]) =>
  execFileSync(process.execPath, ["--import", "tsx", "scripts/gate-run.ts", ...args], {
    encoding: "utf8",
    env: {
      ...process.env,
      DATABASE_URL: requireEnv("TEST_DATABASE_URL"),
      HEAD_SHA: SHA,
      GITHUB_RUN_ID: "42",
      GITHUB_RUN_ATTEMPT: "1",
    },
  });

/** One CI repetition's ledger: calls of each kind, optionally one call still open. */
async function ciRepetition(name: string, settled: [string, number][], openUsd = 0) {
  await LedgerBudget.create(pool, name, 0.5);
  const budget = new LedgerBudget(pool, name);
  for (const [label, usd] of settled) await budget.settle(await budget.reserve(0.05, label), usd);
  if (openUsd) await budget.reserve(openUsd, "judge");
}

describe("a paid gate run's receipt and the project ledger's mirror", () => {
  let receipt: GateReceipt;

  it("writes a receipt counting every repetition, an unsettled call at its worst case", async () => {
    await ciRepetition("ci-hosted-baseline-r5", [
      ["answer", 0.001],
      ["count judge input tokens", 0],
      ["judge", 0.012],
      ["embed query", 0],
    ]);
    await ciRepetition("ci-hosted-baseline-r6", [["answer", 0.002]], 0.04);
    writeFileSync(path.join(dir, "protocol.txt"), "answer-units-1\n");
    const out = path.join(dir, "receipt.json");
    gateRun("receipt", "--stage", "hosted-baseline", "--out", out);
    receipt = JSON.parse(readFileSync(out, "utf8")) as GateReceipt;
    expect(receipt).toMatchObject({
      kind: "gate-receipt",
      stage: "hosted-baseline",
      headSha: SHA,
      runId: "42",
      runAttempt: "1",
      protocol: "answer-units-1",
      totals: { countedUsd: 0.055, generationCalls: 4, tokenCounts: 1 },
    });
    expect(receipt.entries.map((e) => [e.budget, e.countedUsd, e.openEvents])).toEqual([
      ["ci-hosted-baseline-r5", 0.013, 0],
      ["ci-hosted-baseline-r6", 0.042, 1],
    ]);
  });

  it("checks the credit left before the next repetition, from the CI ledger", () => {
    expect(gateRun("credit", "--stage", "hosted-baseline", "--available", "1")).toMatch(
      /Credit check passed: \$0\.055000/,
    );
    expect(() => gateRun("credit", "--stage", "hosted-baseline", "--available", "0.5")).toThrow();
    expect(() => gateRun("credit", "--stage", "hosted-baseline", "--available", "")).toThrow();
  });

  it("holds each repetition's full cap in the project ledger, once", async () => {
    await LedgerBudget.create(pool, "m5-hosted-baseline", 1.5);
    const status = await reserveMirror(pool, "m5-hosted-baseline", "hosted-baseline", SHA, 0.5);
    expect(status).toMatchObject({ reservedUsd: 1.5, openReservations: 3, remainingUsd: 0 });
    await expect(
      reserveMirror(pool, "m5-hosted-baseline", "hosted-baseline", SHA, 0.5),
    ).rejects.toThrow(/already reserved/);
    await expect(
      reserveMirror(pool, "m5-hosted-baseline", "hosted-baseline", "d".repeat(40), 0.5),
    ).rejects.toThrow(/exhausted/);
    await expect(LedgerBudget.retire(pool, "m5-hosted-baseline", "done")).rejects.toThrow(
      /open reservations/,
    );
  });

  it("refuses a receipt that doesn't match, changing nothing", async () => {
    const before = await LedgerBudget.status(pool, "m5-hosted-baseline");
    await expect(
      settleMirror(pool, "m5-hosted-baseline", { ...receipt, headSha: "e".repeat(40) }),
    ).rejects.toThrow(/no open reservation/);
    await expect(
      settleMirror(pool, "m5-hosted-baseline", { ...receipt, runAttempt: "2" }),
    ).rejects.toThrow(/re-run/);
    expect(await LedgerBudget.status(pool, "m5-hosted-baseline")).toEqual(before);
  });

  it("settles each repetition at what it counted, then lets the row retire", async () => {
    const { settled, status } = await settleMirror(pool, "m5-hosted-baseline", receipt);
    expect(settled.map((s) => s.usd)).toEqual([0.013, 0.042, 0]);
    expect(status).toMatchObject({ spentUsd: 0.055, reservedUsd: 0, openReservations: 0 });
    await expect(settleMirror(pool, "m5-hosted-baseline", receipt)).rejects.toThrow(
      /no open reservation/,
    );
    const retired = await LedgerBudget.retire(pool, "m5-hosted-baseline", "stage done");
    expect(retired).toMatchObject({ capUsd: 1.5, spentUsd: 0.055 });
  });
});
