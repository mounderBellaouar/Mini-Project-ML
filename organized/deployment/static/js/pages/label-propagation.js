(async function () {
  const { F, GROUP, esc, row } = Charts;
  const D = await App.data("label_propagation");
  const FR = D.friend;
  const IN = { clinical: "questionnaire", spectrum_pca: "spectrum PCA", "clinical+pca": "B · questionnaire + PCA", "clinical+movement": "A · questionnaire + movement" };
  const ours = D.ours;
  const best = (v, m, r) => ours.find((x) => x.version === v && x.method === m && Math.abs(x.ratio - r) < 1e-9);
  const lr20 = FR.labeled_ratio_comparison.find((r) => Math.abs(r["Labeled Ratio"] - 0.2) < 1e-9);
  App.kpis([
    { v: F.pct(lr20["Balanced Accuracy"]), l: "friend's result", s: "questionnaire + PCA, 20 % labels, k = 3" },
    { v: F.pct(best("B", "label propagation (k=3)", 0.2).bal_acc_mean), l: "same setting, 5 folds", s: "our re-run (version B)" },
    { v: F.pct(best("B", "label spreading", 0.2).bal_acc_mean), l: "label spreading, 20 % labels", s: "k = 10 on 20 PCs, version B" },
    { v: "4", l: "deployed graphs", s: "questionnaire · PCA · A · B" },
  ]);

  // ---------------------------------------------------------------- friend's results
  App.draw(() => {
    const L = FR.labeled_ratio_comparison;
    Charts.line(document.getElementById("c-ratio"), {
      height: 240, series: [{ name: "balanced accuracy", color: "var(--c-7)", points: L.map((r) => [r["Labeled Ratio"], r["Balanced Accuracy"]]) },
        { name: "accuracy", color: "var(--neutral)", points: L.map((r) => [r["Labeled Ratio"], r.Accuracy]), dash: true }],
      xFormat: F.pct0, yFormat: F.pct0, yMin: 0.4, yMax: 1, xLabel: "share of training labels kept", xName: "labels", xTicks: L.map((r) => r["Labeled Ratio"]),
      refY: [{ value: 0.5, label: "chance (bal. acc)" }],
    });
    const K = FR.knn_comparison;
    Charts.bar(document.getElementById("c-knn"), {
      categories: K.map((r) => "k = " + r.n_neighbors), catName: "neighbours",
      series: [{ name: "balanced accuracy", color: "var(--c-7)", values: K.map((r) => r["Balanced Accuracy"]) }],
      yMin: 0, yMax: 1, yFormat: F.pct0, height: 240, valueLabels: true, ref: { value: 0.5, label: "chance" },
      tipExtra: (ci) => row("predicted HC / PD", `${K[ci]["Healthy Predictions"]} / ${K[ci]["Parkinson Predictions"]}`),
    });
    const R = FR.rbf_comparison;
    Charts.line(document.getElementById("c-rbf"), {
      height: 240, xLog: true, series: [{ name: "ROC-AUC", color: "var(--c-4)", points: R.map((r) => [r.Gamma, r["ROC-AUC"]]) }, { name: "balanced accuracy", color: "var(--c-7)", points: R.map((r) => [r.Gamma, r["Balanced Accuracy"]]) }],
      xTicks: R.map((r) => r.Gamma), xFormat: (v) => (v >= 1 ? String(v) : v.toExponential(0)), yFormat: F.f2, yMin: 0.3, yMax: 1, xLabel: "RBF γ (log scale)", xName: "γ =",
    });
    const S = FR.stability_results;
    const mean = S.reduce((a, r) => a + r["Balanced Accuracy"], 0) / S.length;
    Charts.bar(document.getElementById("c-seed"), {
      categories: S.map((r) => String(r.Seed)), catName: "seed", series: [{ name: "balanced accuracy", color: "var(--c-7)", values: S.map((r) => r["Balanced Accuracy"]) }],
      yMin: 0, yMax: 1, yFormat: F.pct0, height: 240, ref: { value: mean, label: `mean ${F.pct(mean)}` }, maxBar: 22,
    });
  });

  // ---------------------------------------------------------------- our 5-fold results
  let ver = "B";
  App.seg("#r-ver", [{ value: "A", label: App.VLABEL.A }, { value: "B", label: App.VLABEL.B }], ver, (v) => { ver = v; drawOurs(); });
  function drawOurs() {
    const meth = ["label propagation (k=3)", "label spreading", "supervised (labeled only)"];
    const col = { "label propagation (k=3)": "var(--c-7)", "label spreading": "var(--c-4)", "supervised (labeled only)": "var(--neutral)" };
    Charts.line(document.getElementById("c-ours"), {
      height: 270, xLog: true,
      series: meth.map((m) => ({ name: m === "supervised (labeled only)" ? "supervised baseline (labeled only)" : m, color: col[m], dash: m.startsWith("supervised"),
        points: ours.filter((r) => r.version === ver && r.method === m && r.ratio < 1).sort((a, b) => a.ratio - b.ratio).map((r) => [r.ratio, r.bal_acc_mean, r.bal_acc_mean - r.bal_acc_std, r.bal_acc_mean + r.bal_acc_std]) })),
      xTicks: [0.05, 0.1, 0.2, 0.3, 0.5], xFormat: F.pct0, yFormat: F.pct0, yMin: 0.4, yMax: 1, xLabel: "share of training labels kept (log scale)", yLabel: "balanced accuracy", xName: "labels",
      tableColumns: [{ label: "method", key: "method" }, { label: "labels", key: "ratio", format: F.pct0, num: true }, { label: "bal. acc", key: "bal_acc_mean", num: true, format: F.f3 }, { label: "sd", key: "bal_acc_std", num: true, format: F.f3 }, { label: "ROC-AUC", key: "roc_auc_mean", num: true, format: F.f3 }],
      tableRows: ours.filter((r) => r.version === ver),
    });
  }
  App.draw(drawOurs);

  // ---------------------------------------------------------------- explore
  let einp = "clinical+pca";
  const INPUTS = ["clinical", "spectrum_pca", "clinical+movement", "clinical+pca"];
  App.seg("#e-input", INPUTS.map((i) => ({ value: i, label: IN[i] })), einp, (v) => { einp = v; drawSpace(); });
  function drawSpace() {
    const xy = D.xy[einp], y = D.y[einp];
    Charts.scatter(document.getElementById("c-space"), {
      height: 360, xLabel: "PC 1", yLabel: "PC 2",
      points: xy.map((p, i) => ({ x: p[0], y: p[1], color: y[i] ? GROUP.PD : GROUP.HC, r: 4, tip: `<b>patient #${i + 1}</b>${row("true diagnosis", y[i] ? "PD" : "HC", y[i] ? GROUP.PD : GROUP.HC)}` })),
      legendItems: [{ name: "PD", color: GROUP.PD, shape: "dot" }, { name: "HC", color: GROUP.HC, shape: "dot" }],
    });
    document.getElementById("e-note").innerHTML = `<h3>${esc(IN[einp])}</h3><p class="muted">The graph links each patient to its 3 nearest neighbours in the full scaled space (this map only shows 2 of its dimensions).
      Label propagation works when PD and HC patients form separate neighbourhoods. On the questionnaire, the HC patients gather on one side (few symptoms); with only the spectrum PCA they are mixed with PD,
      which is why that input alone predicts nearly everyone PD in the friend's study (bal. acc 0.5).</p>`;
  }
  App.draw(drawSpace);

  // ---------------------------------------------------------------- unique: live re-run
  let uinp = "clinical+pca", ratio = 0.2, k = 3, last = null;
  App.seg("#u-input", INPUTS.map((i) => ({ value: i, label: IN[i] })), uinp, (v) => { uinp = v; });
  App.slider("#u-ratio", { min: 0.03, max: 0.9, step: 0.01, value: 0.2, label: "labels kept", format: F.pct0, onInput: (v) => { ratio = v; } });
  App.slider("#u-k", { min: 1, max: 30, step: 1, value: 3, label: "k", format: String, onInput: (v) => { k = v; } });
  const btn = document.getElementById("u-run");
  async function runLP() {
    App.busy(btn, true, "Propagating…");
    try {
      const res = await App.post("/api/label-propagation/run", { input: uinp, ratio, k, seed: +document.getElementById("u-seed").value || 0 });
      last = { res, input: uinp };
      drawRun();
    } catch (e) { App.errorBox(document.getElementById("u-res"), e); }
    App.busy(btn, false);
  }
  function drawRun() {
    if (!last) return;
    const { res, input } = last, xy = D.xy[input], y = D.y[input], lab = new Set(res.labeled);
    const pts = xy.map((p, i) => {
      const pr = res.p[i], unreached = pr === null || pr < 0;
      return { x: p[0], y: p[1], r: lab.has(i) ? 5.5 : 4, color: unreached ? "var(--neutral)" : Charts.rampColor("div", pr), stroke: lab.has(i) ? "var(--text)" : undefined, strokeWidth: lab.has(i) ? 1.6 : 1,
        tip: `<b>patient #${i + 1}</b>${row("true", y[i] ? "PD" : "HC", y[i] ? GROUP.PD : GROUP.HC)}${row(lab.has(i) ? "labeled (kept)" : "propagated P(PD)", unreached ? "no path to a label" : F.f3(pr))}` };
    });
    Charts.scatter(document.getElementById("c-graph"), { points: pts, height: 380, xLabel: "PC 1", yLabel: "PC 2",
      legendItems: [{ name: "P(PD) → 0 (HC)", color: Charts.rampColor("div", 0), shape: "dot" }, { name: "0.5", color: Charts.rampColor("div", 0.5), shape: "dot" }, { name: "→ 1 (PD)", color: Charts.rampColor("div", 1), shape: "dot" }, { name: "no path to a label", color: "var(--neutral)", shape: "dot" }, { name: "ringed = labeled patient", color: "transparent", shape: "dot" }] });
    const m = res.mean, s = res.std;
    const unreached = res.p.filter((v) => v === null || v < 0).length;
    document.getElementById("u-res").innerHTML = `<div class="grid g2" style="gap:8px">
      <div class="card"><div class="muted" style="font-size:12px">balanced accuracy</div><div class="big">${F.pct(m.bal_acc)}</div><div class="faint" style="font-size:12px">± ${F.pct(s.bal_acc)} over 5 folds</div></div>
      <div class="card"><div class="muted" style="font-size:12px">ROC-AUC</div><div class="big">${F.f3(m.roc_auc)}</div><div class="faint" style="font-size:12px">± ${F.f3(s.roc_auc)}</div></div>
      <div class="card"><div class="muted" style="font-size:12px">recall PD / HC</div><b>${F.pct(m.recall_pd)} / ${F.pct(m.recall_hc)}</b></div>
      <div class="card"><div class="muted" style="font-size:12px">labeled · unreached</div><b>${res.labeled.length} · ${unreached}</b><div class="faint" style="font-size:12px">${res.n_iter} iterations</div></div></div>`;
    Charts.bar(document.getElementById("u-hist"), { categories: res.folds.map((f, i) => `fold ${i + 1}`), series: [{ name: "balanced accuracy", color: "var(--c-7)", values: res.folds.map((f) => f.bal_acc) }],
      yMin: 0, yMax: 1, yFormat: F.pct0, height: 170, ref: { value: 0.5, label: "chance" }, table: false, bottom: 30 });
  }
  btn.addEventListener("click", runLP);
  App.draw(drawRun);
  runLP();

  // ---------------------------------------------------------------- try a patient
  App.patientPanel("#patient-panel", {
    slug: "label-propagation", needsWatch: false,
    onResult(res, ctx) {
      const r = res.results;
      const head = r.find((x) => x.input === "clinical+pca") || r[0];
      ctx.out.innerHTML = `<div class="grid g-12"><div>${App.verdict(head.label, head.p, head.threshold, `<p class="muted" style="margin:8px 0 0;font-size:13px">graph on ${esc(IN[head.input])}: the new patient is linked to its 3 nearest patients and receives their propagated labels</p>`)}</div>
        <div class="table-wrap"><table><thead><tr><th>graph built on</th><th>prediction</th><th style="min-width:160px">P(PD) · threshold</th></tr></thead><tbody>
        ${r.map((x) => `<tr><td>${esc(IN[x.input])}</td><td>${App.pill(x.label)}</td><td>${F.f3(x.p)}${Charts.probbar(x.p, x.threshold)}</td></tr>`).join("")}
        </tbody></table>${res.watch.available ? "" : '<p class="notice" style="margin:8px">No smartwatch data: only the questionnaire graph ran.</p>'}</div></div>`;
    },
  });
})();
