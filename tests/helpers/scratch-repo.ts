import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";

/** A throwaway git repository, for evidence that counts only once it's committed. */
export function scratchRepo() {
  const root = mkdtempSync(path.join(os.tmpdir(), "eval-repo-"));
  const git = (...args: string[]) =>
    execFileSync("git", ["-C", root, ...args], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    }).trim();
  git("init", "-q");
  git("config", "user.email", "test@example.invalid");
  git("config", "user.name", "test");
  git("config", "commit.gpgsign", "false");
  git("config", "core.autocrlf", "false");
  return {
    root,
    git,
    commit(message = "evidence") {
      git("add", "-A");
      git("commit", "-q", "--allow-empty", "-m", message);
    },
    remove() {
      rmSync(root, { recursive: true, force: true });
    },
  };
}
