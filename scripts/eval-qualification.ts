// Explicit release qualification. Offline: no provider, database, budget or billing call.
import { writeFile } from "node:fs/promises";
import { parseArgs } from "node:util";
import { format } from "prettier";
import {
  prepareAiQualification,
  qualifiedJudge,
  QUALIFICATION_FILE,
} from "../src/lib/eval/qualification";

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: { review: { type: "string" }, "authorized-on": { type: "string" } },
});
if (positionals[0] === "prepare") {
  if (!values.review || !values["authorized-on"])
    throw new Error("Use --review ID --authorized-on YYYY-MM-DD");
  const policy = await prepareAiQualification(values.review, values["authorized-on"]);
  await writeFile(QUALIFICATION_FILE, await format(JSON.stringify(policy), { parser: "json" }), {
    flag: "wx",
  });
  console.log(
    `Wrote ${QUALIFICATION_FILE}. Commit it to activate AI-reviewed release qualification. Spending is not authorized.`,
  );
} else if (!positionals.length || positionals[0] === "status") {
  const judge = await qualifiedJudge();
  if (judge.judgeId === null) {
    console.log(judge.reason);
    process.exitCode = 1;
  } else
    console.log(
      JSON.stringify({
        qualified: true,
        mode: "basis" in judge ? "ai-review" : "human",
        humanValidation: !("basis" in judge),
        judgeId: judge.judgeId,
        rubric: judge.rubric,
        parserPolicy: judge.parserPolicy,
      }),
    );
} else throw new Error("Use prepare or status");
