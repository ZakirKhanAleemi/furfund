// node check_js.js model.json reference.json : compares JS predictions with Python's
const fs = require("fs");
const path = require("path");
const { predict, textScore } = require(process.argv[4] || path.join(__dirname, "../app/gbdt.js"));
const m = JSON.parse(fs.readFileSync(process.argv[2]));
const ref = JSON.parse(fs.readFileSync(process.argv[3]));
let worst = 0, worstText = 0;
for (const r of ref) {
  const a = Math.abs(predict(m.long_stay, r) - r.p_long_stay), b = Math.abs(predict(m.speed, r) - r.speed_raw);
  worst = Math.max(worst, a, b);
  if (m.text && r.Description !== undefined) worstText = Math.max(worstText, Math.abs(textScore(m.text, r.Description) - r.text_score_live));
}
console.log("rows", ref.length, "trees max abs diff", worst, "text score max abs diff", worstText);
process.exit(worst < 1e-6 && worstText < 1e-4 ? 0 : 1);
