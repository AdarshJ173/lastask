// Checks the browser port against the Python: node webdemo/check.mjs
// The cases in docs/demo/model.json were written by webdemo/export.py with
// study.forward (weights) and lastask.decide (receipts).
import { readFileSync } from "node:fs";
import { weights, decide } from "../docs/demo/lastask.js";

const model = JSON.parse(readFileSync(new URL("../docs/demo/model.json", import.meta.url)));
let bad = 0, wdiff = 0;
for (const c of model.cases) {
  const bw = weights(model, c.cand, c.qs);
  const off = bw.w.map((x, i) => Math.abs(x - c.w[i])).concat([Math.abs(bw.b - c.b)]);
  wdiff = Math.max(wdiff, ...off);
  const p = decide(c.b, c.w, i => c.votes[i]);
  const same = p.decision === c.decision && p.lower === c.lower && p.upper === c.upper &&
    JSON.stringify(p.asked) === JSON.stringify(c.asked);
  if (!same || Math.max(...off) > 0) bad++;
}
console.log(`${model.cases.length} cases, ${bad} mismatches, largest integer weight difference ${wdiff}`);
process.exit(bad ? 1 : 0);
