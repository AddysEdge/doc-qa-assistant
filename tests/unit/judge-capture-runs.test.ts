import { mkdtemp, readdir } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  runCaptureDir,
  saveCapture,
  type CapturedReply,
} from "../../src/lib/eval/judge-diagnostic";

const reply = (runId: string): CapturedReply => ({
  attempt: 1,
  text: "{}",
  stopReason: "end_turn",
  servedBy: "m",
  usage: [],
  countedInputTokens: 1,
  countMs: 1,
  generationMs: 1,
  costUsd: 0,
  reservationUsd: 0,
  parseProblem: null,
  capturedAt: "t",
  runId,
  itemId: "d072",
  judgeId: "j",
  inputHash: "h",
});

describe("captured judge replies of several runs in one invocation", () => {
  it("keeps the same item's reply from each run, in that run's own folder", async () => {
    const dir = await mkdtemp(path.join(os.tmpdir(), "judge-runs-"));
    const run2 = "efe14db7696aa15d27f0f7b0ee2b7c7b27ce40cdb33d94fd76ab29105cfc432b";
    const run3 = "60df0cfdb33c9eb10eae92fd08af99b13445ae9cb60e7ad11598f206d6856c82";
    await saveCapture(runCaptureDir(dir, run2), reply(run2));
    await saveCapture(runCaptureDir(dir, run3), reply(run3)); // collided in one shared folder
    expect((await readdir(dir)).sort()).toEqual(["run-60df0cfdb33c", "run-efe14db7696a"]);
    expect(await readdir(runCaptureDir(dir, run3))).toEqual(["d072-attempt-1.json"]);
  });

  it("still saves each reply once within a run", async () => {
    const dir = await mkdtemp(path.join(os.tmpdir(), "judge-runs-"));
    const run = "efe14db7696aa15d27f0f7b0ee2b7c7b27ce40cdb33d94fd76ab29105cfc432b";
    await saveCapture(runCaptureDir(dir, run), reply(run));
    await expect(saveCapture(runCaptureDir(dir, run), reply(run))).rejects.toThrow(/EEXIST/);
  });
});
