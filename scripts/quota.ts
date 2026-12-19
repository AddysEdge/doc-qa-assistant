// Request quotas per tier, counted in Postgres across processes and restarts.
//   npm run quota -- status [--tier free|paid] [--group gemini-3.8-flash] [--date 2026-10-19]
//   npm run quota -- reconcile --group gemini-3.8-flash [--tier paid] --date 2026-10-18 --used 11 --note "…"
// The tier defaults to GEMINI_TIER (free when unset). Status lists the recorded groups of both
// tiers when neither --tier nor --group is given. Reconcile brings a Pacific day's count up to what
// AI Studio's rate-limit page showed. It never lowers a count.
import { parseArgs } from "node:util";
import pg from "pg";
import {
  pacificDate,
  QUOTA_GROUPS,
  QuotaTracker,
  quotaGroupFor,
  type QuotaGroup,
  type QuotaTier,
} from "../src/lib/cost/quota";
import { loadDotEnv, requireEnv } from "../src/lib/env";

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    group: { type: "string" },
    tier: { type: "string" },
    date: { type: "string" },
    used: { type: "string" },
    note: { type: "string" },
  },
});
loadDotEnv();
const command = positionals[0] ?? "status";
if (!["status", "reconcile"].includes(command)) {
  throw new Error(
    "Usage: npm run quota -- status|reconcile [--tier free|paid] [--group <model>] [--date YYYY-MM-DD]",
  );
}
const date = values.date ?? pacificDate(new Date());
if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) throw new Error(`--date must be YYYY-MM-DD, got ${date}`);
const tierName = values.tier ?? (process.env.GEMINI_TIER?.trim() || "free");
if (tierName !== "free" && tierName !== "paid") throw new Error("--tier must be free or paid");
const tier: QuotaTier = tierName;

const describe = (group: QuotaGroup) => {
  const l = group.limits;
  if (!l) return `limits UNVERIFIED for the ${group.tier} tier, so nothing is sent`;
  return (
    `${l.perDay}/day, ${l.perMinute}/min (${l.tier} tier, project ${l.project}; ` +
    `checked ${l.checkedOn}: ${l.source})`
  );
};

const pool = new pg.Pool({ connectionString: requireEnv("DATABASE_URL") });
try {
  if (command === "reconcile") {
    if (!values.group || values.used === undefined || !values.note) {
      throw new Error("reconcile needs --group, --used and --note (where the number came from)");
    }
    const tracker = new QuotaTracker(pool, quotaGroupFor(values.group, tier));
    const result = await tracker.reconcile(date, Number(values.used), values.note);
    console.log(`${tracker.group.name} on ${date}: ${result.before} → ${result.after} requests.`);
  }
  const groups = values.group
    ? [quotaGroupFor(values.group, tier)]
    : values.tier
      ? Object.values(QUOTA_GROUPS[tier])
      : [...Object.values(QUOTA_GROUPS.free), ...Object.values(QUOTA_GROUPS.paid)];
  for (const group of groups) {
    const usage = await new QuotaTracker(pool, group).usage(date);
    console.log(
      `${group.name} on ${date} (Pacific): ${usage.used} used; ${describe(group)}. ` +
        `Recorded ${usage.recorded}, reconciled ${usage.adjusted}.`,
    );
  }
} finally {
  await pool.end();
}
