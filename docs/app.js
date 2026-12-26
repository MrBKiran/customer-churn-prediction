const LABEL = { gender: "Gender", Partner: "Has a partner", Dependents: "Has dependents", PhoneService: "Phone service",
  MultipleLines: "Multiple lines", InternetService: "Internet service", OnlineSecurity: "Online security",
  OnlineBackup: "Online backup", DeviceProtection: "Device protection", TechSupport: "Tech support",
  StreamingTV: "Streaming TV", StreamingMovies: "Streaming movies", Contract: "Contract", PaperlessBilling: "Paperless billing",
  PaymentMethod: "Payment method", SeniorCitizen: "Senior citizen", tenure: "Months with the company",
  MonthlyCharges: "Monthly charge", TotalCharges: "Total charged so far" };
const ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];
const MAIN = ["Contract", "InternetService", "PaymentMethod"];
const PRESETS = {
  "New fiber, monthly": { tenure: 2, MonthlyCharges: 85, Contract: "Month-to-month", InternetService: "Fiber optic", PaymentMethod: "Electronic check", PaperlessBilling: "Yes" },
  "Mid-term DSL": { tenure: 28, MonthlyCharges: 60, Contract: "One year", InternetService: "DSL", PaymentMethod: "Mailed check", PaperlessBilling: "No" },
  "Long-standing, two-year": { tenure: 64, MonthlyCharges: 95, Contract: "Two year", InternetService: "Fiber optic", PaymentMethod: "Credit card (automatic)", PaperlessBilling: "No" },
};

loadData().then((m) => {
  const account = { ...m.typical, SeniorCitizen: 0, MonthlyCharges: Math.round(m.typical.MonthlyCharges) };
  const fields = {};
  const pct = (p) => Math.round(p * 100) + "%";
  const shown = (v) => (typeof v === "number" ? v.toLocaleString("en-US", { maximumFractionDigits: 2 }) : String(v));

  function sync() {
    // Keep dependent answers consistent, as they are in the data.
    const noNet = account.InternetService === "No", noPhone = account.PhoneService === "No";
    for (const n of ADDONS) account[n] = noNet ? "No internet service" : account[n] === "No internet service" ? "No" : account[n];
    account.MultipleLines = noPhone ? "No phone service" : account.MultipleLines === "No phone service" ? "No" : account.MultipleLines;
    account.TotalCharges = Math.round(account.tenure * account.MonthlyCharges * 100) / 100;
    for (const [n, f] of Object.entries(fields)) f.value = account[n];
    for (const n of ADDONS) fields[n].disabled = noNet;
    fields.MultipleLines.disabled = noPhone;
    $("#tenure-out").textContent = account.tenure;
    $("#charge-out").textContent = "$" + account.MonthlyCharges;
  }

  const select = (name) => {
    const f = m.categorical.find((c) => c.name === name);
    fields[name] = el("select", { onchange: (e) => { account[name] = e.target.value; render(); } },
      f.values.map((v) => el("option", { value: v }, v)));
    return el("label", {}, LABEL[name], fields[name]);
  };
  const slider = (name, id, min, max, step) => {
    fields[name] = el("input", { type: "range", min, max, step, oninput: (e) => { account[name] = Number(e.target.value); render(); } });
    return el("label", {}, LABEL[name] + ": ", el("span", { id }), fields[name]);
  };

  $(".controls").append(
    el("div", { class: "row", style: "margin-bottom:16px" }, Object.entries(PRESETS).map(([name, p]) =>
      el("button", { type: "button", onclick: () => { Object.assign(account, p); render(); } }, name))),
    slider("tenure", "tenure-out", 0, 72, 1), slider("MonthlyCharges", "charge-out", 18, 120, 1),
    ...MAIN.map(select),
    el("details", {}, el("summary", {}, "More details"),
      el("label", { style: "margin-top:12px" }, el("input", { type: "checkbox", onchange: (e) => { account.SeniorCitizen = e.target.checked ? 1 : 0; render(); } }), " Senior citizen"),
      m.categorical.map((c) => c.name).filter((n) => !MAIN.includes(n)).map(select)));

  function distribution(risk) {
    const W = 640, H = 170, base = 140, max = Math.max(...m.histogram.map((b) => b.total));
    const x = (p) => p * W;
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Test accounts by risk score. This account is at ${pct(risk)}.` });
    m.histogram.forEach((b, i) => {
      const h = (b.total / max) * 110;
      const bar = sv("rect", { class: "bar", x: x(i / 20) + 1, y: base - h, width: W / 20 - 2, height: h, rx: 3,
        fill: (i + 0.5) / 20 >= m.cutoff ? "var(--accent)" : "var(--line)" });
      svg.append(tooltip(bar, `Score ${i * 5} to ${i * 5 + 5}%\n${b.total} accounts, ${b.total ? pct(b.churned / b.total) : "0%"} churned`));
    });
    svg.append(
      sv("line", { x1: 0, x2: W, y1: base, y2: base, stroke: "var(--muted)" }),
      sv("line", { x1: x(m.cutoff), x2: x(m.cutoff), y1: 20, y2: base, stroke: "var(--ink)", "stroke-dasharray": "4 4" }),
      sv("text", { x: x(m.cutoff) + (risk > m.cutoff ? -6 : 6), y: 28, "text-anchor": risk > m.cutoff ? "end" : "start" }, `contact list above ${pct(m.cutoff)}`),
      sv("path", { class: "marker", d: `M${x(risk) - 8} 4 h16 l-8 14 z`, fill: "var(--ink)" }),
      sv("line", { class: "marker", x1: x(risk), x2: x(risk), y1: 18, y2: base, stroke: "var(--ink)", "stroke-width": 2 }),
      ...[0, 0.25, 0.5, 0.75, 1].map((p) => sv("text", { x: x(p), y: base + 18, "text-anchor": p === 0 ? "start" : p === 1 ? "end" : "middle" }, pct(p))));
    return svg;
  }

  function render() {
    sync();
    const risk = Churn.score(m, account);
    const near = Math.abs(risk - m.cutoff) <= 0.1;
    const effects = Churn.effects(m, account);
    const biggest = Math.max(...effects.map((e) => Math.abs(e.effect)), 0.01);
    $("#result").replaceChildren(
      el("div", { class: "figure" }, pct(risk)),
      el("p", {}, near ? "Close to the contact cutoff, so worth a human look."
        : risk >= m.cutoff ? "On the contact list: among the accounts most like those that left."
        : "Below the contact cutoff."),
      distribution(risk),
      el("p", { class: "small muted" }, `Bars are ${m.test.accounts} test accounts by score. Hover or focus a bar to see how many of them left.`),
      el("h3", {}, "What moves this score, compared with a typical account"),
      table(["Detail", "Effect on score", "This account", "Typical"], effects.map((e) => [
        LABEL[e.feature],
        el("span", {}, el("span", { class: "bar", style: `display:inline-block;height:10px;border-radius:3px;margin-right:8px;width:${(Math.abs(e.effect) / biggest) * 90}px;background:${e.effect > 0 ? "var(--accent)" : "var(--s1)"}` }),
          `${e.effect > 0 ? "raises" : "lowers"} by ${Math.abs(e.effect * 100).toFixed(1)} points`), shown(e.value), shown(e.typical)])),
      el("p", { class: "small muted" }, "These show how the model reacts. They do not show what would keep a customer."));
  }

  const report = el("div", {});
  $("#batch").append(
    el("label", { class: "field" }, "Score a CSV file with the training columns. It stays in your browser.",
      el("input", { type: "file", accept: ".csv,text/csv", onchange: async (e) => {
        const file = e.target.files[0];
        if (!file) return;
        try {
          const { scored, rejected } = Churn.batch(m, parseCSV(await file.text()));
          scored.sort((a, b) => b.risk - a.risk);
          report.replaceChildren(
            el("p", {}, `${scored.length} scored, ${rejected.length} rejected, ${scored.filter((r) => r.review).length} to review.`),
            el("button", { type: "button", class: "primary", onclick: () => download("churn_scores.csv", toCSV(scored)) }, "Download scores"),
            table(["Row", "Risk", "Contact", "Note"], scored.slice(0, 20).map((r) => [r.row + 1, pct(r.risk), r.contact ? "yes" : "no", r.warning || (r.review ? "near cutoff" : "")])),
            rejected.length ? table(["Rejected row", "Reason"], rejected.slice(0, 20).map((r) => [r.row + 1, r.reason])) : "");
        } catch (err) {
          report.replaceChildren(el("p", { class: "error" }, err.message));
        }
      } })), report);

  $("#evidence").append(
    el("h2", {}, "How well it works"),
    el("p", {}, `Measured on ${m.test.accounts} accounts the model never saw.`),
    table(["Measure", "Value"], [["ROC-AUC", m.test.roc_auc.toFixed(3)], ["Average precision", m.test.average_precision.toFixed(3)],
      ["Brier score (lower is better)", m.test.brier.toFixed(3)], ["Share of leavers found in the top 10% of scores", pct(m.test.recall_top_decile)]]),
    el("p", { style: "margin-top:12px" }, "This page runs the logistic regression model. The repository also trains CatBoost, which scores about the same. The data is one snapshot, so this is not a forecast."));
  render();
});
