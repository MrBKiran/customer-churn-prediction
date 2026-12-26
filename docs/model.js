// Logistic regression exported by src/churn/export.py
const Churn = (() => {
  const num = (v, fallback) => (v === "" || v === null || v === undefined || Number.isNaN(Number(v)) ? fallback : Number(v));
  function score(m, a) {
    let z = m.intercept;
    for (const f of m.numeric) z += (f.coef * (num(a[f.name], f.median) - f.mean)) / f.scale;
    for (const f of m.categorical) {
      const i = f.values.indexOf(a[f.name]);
      if (i >= 0) z += f.coefs[i];
    }
    return 1 / (1 + Math.exp(-z));
  }
  function effects(m, a) {
    const base = score(m, a);
    return [...m.numeric, ...m.categorical]
      .map((f) => ({ feature: f.name, value: a[f.name], typical: m.typical[f.name],
        effect: base - score(m, { ...a, [f.name]: m.typical[f.name] }) }))
      .sort((x, y) => Math.abs(y.effect) - Math.abs(x.effect)).slice(0, 5);
  }
  function batch(m, rows) {
    const need = [...m.numeric, ...m.categorical].map((f) => f.name);
    const missing = need.filter((n) => !rows.length || !(n in rows[0]));
    if (missing.length) throw new Error("Missing columns: " + missing.join(", "));
    const scored = [], rejected = [];
    rows.forEach((r, row) => {
      const t = Number(r.tenure), c = Number(r.MonthlyCharges);
      if (r.tenure === "" || r.MonthlyCharges === "" || Number.isNaN(t) || Number.isNaN(c)) rejected.push({ row, reason: "tenure or MonthlyCharges not a number" });
      else if (t < 0 || c < 0 || Number(r.TotalCharges) < 0) rejected.push({ row, reason: "negative value" });
      else {
        const warn = m.categorical.filter((f) => !f.values.includes(r[f.name])).map((f) => `unseen ${f.name}: ${r[f.name]}`);
        if (r.TotalCharges === "") warn.push("TotalCharges missing");
        const risk = score(m, r);
        scored.push({ row, risk: Number(risk.toFixed(4)), contact: risk >= m.cutoff,
          review: Math.abs(risk - m.cutoff) <= 0.1, warning: warn.join("; ") });
      }
    });
    return { scored, rejected };
  }
  return { score, effects, batch };
})();
if (typeof module !== "undefined") module.exports = Churn;
