// node check_js.js model.json reference.json : compares JS predictions with Python's
const fs = require("fs");
const path = require("path");
const { predict, textScore } = require(process.argv[4] || path.join(__dirname, "../app/gbdt.js"));
const m = JSON.parse(fs.readFileSync(process.argv[2]));
const ref = JSON.parse(fs.readFileSync(process.argv[3]));
// word count rule shared with app/index.html features(): two Chinese characters count as one word
function words(desc) {
  desc = String(desc || "").trim();
  const cjk = (desc.match(/[\u4e00-\u9fff]/g) || []).length;
  const rest = desc.replace(/[\u4e00-\u9fff]/g, " ").replace(/[\u3000-\u303f\uff00-\uffef]/g, " ").trim();
  return (rest ? rest.split(/\s+/).length : 0) + Math.floor((cjk + 1) / 2);
}
let worst = 0, worstText = 0, wordMismatch = 0;
for (const r of ref) {
  const a = Math.abs(predict(m.long_stay, r) - r.p_long_stay), b = Math.abs(predict(m.speed, r) - r.speed_raw);
  worst = Math.max(worst, a, b);
  if (r.Description !== undefined && r.desc_words !== undefined && words(r.Description) !== r.desc_words) wordMismatch++;
  if (m.text && r.Description !== undefined) worstText = Math.max(worstText, Math.abs(textScore(m.text, r.Description) - r.text_score_live));
}
console.log("rows", ref.length, "trees max abs diff", worst, "text score max abs diff", worstText, "word count mismatches", wordMismatch);
process.exit(worst < 1e-6 && worstText < 1e-4 && wordMismatch === 0 ? 0 : 1);
