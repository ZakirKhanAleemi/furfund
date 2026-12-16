// Minimal LightGBM JSON (dump_model) evaluator for the browser. No dependencies.
(function (root) {
  function goLeft(node, x) {
    let v = x[node.split_feature];
    const isNaN_ = v === null || v === undefined || Number.isNaN(v);
    if (node.decision_type === "==") {
      if (isNaN_) { if (node.missing_type === "NaN") return false; v = 0; }
      if (v < 0) return false;
      const cats = String(node.threshold).split("||").map(Number);
      return cats.includes(Math.trunc(v));
    }
    if (node.missing_type === "NaN" && isNaN_) return node.default_left;
    if (isNaN_) v = 0;
    if (node.missing_type === "Zero" && v === 0) return node.default_left;
    return v <= node.threshold;
  }
  function tree(node, x) {
    while (node.split_index !== undefined) node = goLeft(node, x) ? node.left_child : node.right_child;
    return node.leaf_value;
  }
  function raw(model, x) {
    let s = 0;
    for (const t of model.tree_info) s += tree(t.tree_structure, x);
    return s;
  }
  function predict(model, xObj) {
    const x = model.feature_names.map((f) => (xObj[f] === undefined ? NaN : Number(xObj[f])));
    const r = raw(model, x);
    return String(model.objective).startsWith("binary") ? 1 / (1 + Math.exp(-r)) : r;
  }
  // TF-IDF (sublinear tf, l2 norm) + logistic score of a description, same as the notebook
  function textScore(tm, text) {
    if (!tm._index) { tm._index = new Map(tm.terms.map((t, i) => [t, i])); }
    const counts = new Map();
    for (const tok of String(text || "").toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || []) {
      const i = tm._index.get(tok);
      if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
    }
    let norm = 0; const w = [];
    for (const [i, c] of counts) { const v = (1 + Math.log(c)) * tm.idf[i]; w.push([i, v]); norm += v * v; }
    norm = Math.sqrt(norm) || 1;
    let s = tm.intercept;
    for (const [i, v] of w) s += (v / norm) * tm.coef[i];
    return s;
  }
  root.GBDT = { predict, textScore };
  if (typeof module !== "undefined") module.exports = { predict, textScore };
})(typeof window !== "undefined" ? window : globalThis);
