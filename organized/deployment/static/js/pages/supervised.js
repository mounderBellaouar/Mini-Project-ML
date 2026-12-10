(async function () {
  const { F, GROUP, esc, row } = Charts;
  const D = await App.data("supervised");
  const MODELS = ["LogReg", "SVM", "RF"];
  const MCOL = { LogReg: "var(--c-7)", SVM: "var(--c-4)", RF: "var(--c-6)" };
  const INPUTS = ["clinical", "movement", "spectrum_pca", "clinical+movement", "clinical+pca"];
  const DESC = { clinical: "age, gender, handedness, family history, 30 non-motor symptoms", movement: "1064 smartwatch movement features",
    spectrum_pca: "50 PCA components of the log spectra", "clinical+movement": "version A = questionnaire + movement features",
    "clinical+pca": "version B = questionnaire + spectrum PCA" };
  const NEG = { PD_vs_HC: "HC", PD_vs_DD: "DD" };
  const TASKN = { PD_vs_HC: "PD vs HC", PD_vs_DD: "PD vs DD" };
  const IN = (i) => App.INPUT_LABEL[i] || i;

  document.getElementById("inputs-table").innerHTML = INPUTS.map((i) => `<tr><td><b>${esc(IN(i))}</b></td><td>${esc(DESC[i])}</td><td class="num">${D.inputs[i]}</td></tr>`).join("");
  const cv = D.cv;
  const hc = cv.filter((r) => r.task === "PD_vs_HC").sort((a, b) => b.bal_acc_tuned_mean - a.bal_acc_tuned_mean);
  const dd = cv.filter((r) => r.task === "PD_vs_DD").sort((a, b) => b.bal_acc_tuned_mean - a.bal_acc_tuned_mean);
  App.kpis([
    { v: F.pct(hc[0].bal_acc_tuned_mean), l: "best PD vs HC", s: `${hc[0].model} · ${IN(hc[0].features)}` },
    { v: F.f3(hc[0].roc_auc_mean), l: "its ROC-AUC", s: "5-fold mean" },
    { v: F.pct(dd[0].bal_acc_tuned_mean), l: "best PD vs DD", s: `${dd[0].model} · ${IN(dd[0].features)}` },
    { v: "30", l: "deployed classifiers", s: "2 tasks × 5 inputs × 3 models" },
  ]);

  // ---------------------------------------------------------------- results
  let task = "PD_vs_HC", metric = "bal_acc_tuned";
  const MET = { bal_acc_tuned: "balanced accuracy (tuned threshold)", bal_acc_default: "balanced accuracy (threshold 0.5)", roc_auc: "ROC-AUC" };
  App.seg("#r-task", [{ value: "PD_vs_HC", label: "PD vs HC" }, { value: "PD_vs_DD", label: "PD vs DD" }], task, (v) => { task = v; drawResults(); });
  App.seg("#r-metric", [{ value: "bal_acc_tuned", label: "Bal. acc (tuned)" }, { value: "bal_acc_default", label: "Bal. acc (0.5)" }, { value: "roc_auc", label: "ROC-AUC" }], metric, (v) => { metric = v; drawResults(); });
  function drawResults() {
    const get = (i, m, k) => { const r = cv.find((x) => x.task === task && x.features === i && x.model === m); return r ? r[`${metric}_${k}`] : null; };
    Charts.bar(document.getElementById("c-results"), {
      categories: INPUTS, catLabel: IN, catName: "input",
      series: MODELS.map((m) => ({ name: m, color: MCOL[m], values: INPUTS.map((i) => get(i, m, "mean")), err: INPUTS.map((i) => get(i, m, "std")) })),
      yMin: 0.5, yMax: 1, yFormat: F.pct0, yLabel: MET[metric], height: 300, ref: { value: 0.5, label: "chance" },
    });
    const rows = cv.filter((r) => r.task === task).sort((a, b) => b[`${metric}_mean`] - a[`${metric}_mean`]);
    const b = rows[0], w = rows[rows.length - 1];
    const combo = rows.filter((r) => r.features.includes("+"))[0], clin = rows.filter((r) => r.features === "clinical")[0];
    document.getElementById("r-cards").innerHTML = `
      <div class="card"><h3>Best</h3><div class="big">${F.pct(b[metric + "_mean"])}</div><div class="muted">${b.model} on ${esc(IN(b.features))}</div></div>
      <div class="card"><h3>Questionnaire alone → combined</h3><div class="big">${F.pct(clin[metric + "_mean"])} → ${F.pct(combo[metric + "_mean"])}</div><div class="muted">adding the smartwatch to the questionnaire (best model of each)</div></div>
      <div class="card"><h3>Weakest</h3><div class="big">${F.pct(w[metric + "_mean"])}</div><div class="muted">${w.model} on ${esc(IN(w.features))}${metric === "bal_acc_default" ? " — at 0.5 the RF predicts almost everyone PD, hence the tuned threshold" : ""}</div></div>`;
  }
  App.draw(drawResults);

  // ---------------------------------------------------------------- explore
  let einp = "clinical+pca", feat = 0;
  App.seg("#e-input", [{ value: "clinical+movement", label: "A · questionnaire + movement" }, { value: "clinical+pca", label: "B · questionnaire + PCA" }], einp, (v) => { einp = v; feat = 0; drawExplore(); });
  function density(vals, lo, hi, n) {
    const bins = new Array(n).fill(0), w = (hi - lo) / n || 1;
    vals.forEach((v) => { if (v === null || isNaN(v)) return; bins[Math.min(n - 1, Math.max(0, Math.floor((v - lo) / w)))]++; });
    const tot = vals.length || 1;
    return bins.map((b, i) => [lo + (i + 0.5) * w, b / tot]);
  }
  function drawDist(f) {
    const host = document.getElementById("c-dist");
    const all = f.PD.concat(f.HC).filter((v) => v !== null);
    const uniq = new Set(all.map((v) => Math.round(v * 1000) / 1000));
    document.getElementById("dist-title").textContent = f.feature;
    if (uniq.size <= 2) {
      const share = (a) => a.filter((v) => v > 0.5).length / a.length;
      Charts.bar(host, { categories: ["PD", "HC"], series: [{ name: "share with value 1 (yes / male / right)", color: "var(--c-1)", colors: [GROUP.PD, GROUP.HC], values: [share(f.PD), share(f.HC)] }],
        yMin: 0, yMax: 1, yFormat: F.pct0, height: 240, valueLabels: true, legend: false, table: false });
      document.getElementById("dist-note").textContent = "binary variable: share of patients with the answer yes in each group";
    } else {
      const sorted = all.slice().sort((a, b) => a - b);
      const lo = sorted[Math.floor(sorted.length * 0.01)], hi = sorted[Math.floor(sorted.length * 0.99)];
      const clip = (a) => a.map((v) => Math.min(hi, Math.max(lo, v)));
      Charts.line(host, { height: 240, series: [{ name: `PD (n=${f.PD.length})`, color: GROUP.PD, points: density(clip(f.PD), lo, hi, 18) }, { name: `HC (n=${f.HC.length})`, color: GROUP.HC, points: density(clip(f.HC), lo, hi, 18) }],
        yFormat: F.pct0, yLabel: "share of patients", xName: "value ≈", xFormat: F.auto, yMin: 0 });
      const med = (a) => { const s = a.slice().sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
      document.getElementById("dist-note").textContent = `median PD ${F.auto(med(f.PD))} · median HC ${F.auto(med(f.HC))} (1–99 % range shown)`;
    }
  }
  function drawExplore() {
    const E = D.explore[einp];
    Charts.hbar(document.getElementById("c-imp"), {
      rows: E.map((f, i) => ({ label: f.feature, value: f.importance, color: i === feat ? "var(--accent)" : "var(--neutral)",
        tip: `<b>${esc(f.feature)}</b>${row("RF importance", F.f3(f.importance))}<div class="faint">click to compare PD and HC</div>` })),
      format: F.f3, labelWidth: 230, valueName: "importance", onClick: (r, i) => { feat = i; drawExplore(); },
    });
    drawDist(E[feat]);
  }
  App.draw(drawExplore);

  // ---------------------------------------------------------------- unique: threshold
  const tTask = document.getElementById("t-task"), tIn = document.getElementById("t-input"), tM = document.getElementById("t-model");
  tTask.innerHTML = Object.keys(TASKN).map((t) => `<option value="${t}">${TASKN[t]}</option>`).join("");
  tIn.innerHTML = INPUTS.map((i) => `<option value="${i}">${esc(IN(i))}</option>`).join("");
  tM.innerHTML = MODELS.map((m) => `<option>${m}</option>`).join("");
  tIn.value = "clinical+pca"; tM.value = "RF";
  let thr = 0.5, cur = null;
  const sl = App.slider("#t-slider", { min: 0, max: 1, step: 0.005, value: 0.5, label: "threshold", format: F.f3, onInput: (v) => { thr = v; drawThr(); } });
  function pick() {
    cur = D.oof[`${tTask.value}|${tIn.value}|${tM.value}`];
    cur.roc = Charts.roc(cur.s, cur.y);
    thr = cur.thr; sl.set(thr); drawThr();
  }
  [tTask, tIn, tM].forEach((e) => e.addEventListener("change", pick));
  document.getElementById("t-best").addEventListener("click", () => { thr = cur.thr; sl.set(thr); drawThr(); });
  document.getElementById("t-half").addEventListener("click", () => { thr = 0.5; sl.set(thr); drawThr(); });
  function drawThr() {
    if (!cur) return;
    const neg = NEG[tTask.value];
    let tp = 0, fn = 0, fp = 0, tn = 0;
    cur.s.forEach((v, i) => { const p = v >= thr; if (cur.y[i] === 1) p ? tp++ : fn++; else p ? fp++ : tn++; });
    const sens = tp / (tp + fn), spec = tn / (tn + fp), bal = (sens + spec) / 2;
    Charts.heatmap(document.getElementById("c-cm"), {
      rows: ["true PD", `true ${neg}`], cols: ["predicted PD", `predicted ${neg}`], values: [[tp, fn], [fp, tn]], min: 0, max: Math.max(tp, fn, fp, tn),
      showValues: true, format: F.int, labelWidth: 70, colLabelHeight: 26, rotate: 0, cellH: 64, scale: false,
      tip: (i, j, v) => `<b>${["true PD", "true " + neg][i]} → ${["predicted PD", "predicted " + neg][j]}</b>${row("patients", v)}`,
    });
    document.getElementById("t-metrics").innerHTML = `<div class="grid g3" style="gap:8px">
      <div class="card"><div class="muted" style="font-size:12px">sensitivity</div><b>${F.pct(sens)}</b></div>
      <div class="card"><div class="muted" style="font-size:12px">specificity</div><b>${F.pct(spec)}</b></div>
      <div class="card"><div class="muted" style="font-size:12px">balanced acc.</div><b>${F.pct(bal)}</b></div></div>`;
    Charts.line(document.getElementById("c-roc"), {
      height: 250, series: [{ name: `ROC (AUC ${F.f3(cur.roc.auc)})`, color: "var(--c-1)", points: cur.roc.points.map((p) => [p[0], p[1]]) }],
      xMin: 0, xMax: 1, yMin: 0, yMax: 1, diagonal: true, xLabel: "1 − specificity", yLabel: "sensitivity", xFormat: F.f2, yFormat: F.f2, markers: false, legend: false, xName: "1 − spec.",
      marks: [{ x: 1 - spec, y: sens, color: "var(--c-2)", label: `thr ${F.f2(thr)}` }],
    });
    const n = 20, binsP = new Array(n).fill(0), binsN = new Array(n).fill(0);
    cur.s.forEach((v, i) => { const b = Math.min(n - 1, Math.floor(v * n)); (cur.y[i] === 1 ? binsP : binsN)[b]++; });
    const nP = cur.y.filter((v) => v === 1).length, nN = cur.y.length - nP;
    const api = Charts.line(document.getElementById("c-hist"), {
      height: 250, xMin: 0, xMax: 1, yMin: 0, series: [{ name: "PD", color: GROUP.PD, points: binsP.map((b, i) => [(i + 0.5) / n, b / nP]) },
        { name: neg, color: GROUP[neg], points: binsN.map((b, i) => [(i + 0.5) / n, b / nN]) }], yFormat: F.pct0, xFormat: F.f2, xLabel: "out-of-fold score", xName: "score ≈",
    });
    const yb = api.y.inv ? api.y(0) : 0;
    Charts.s("line", { x1: api.x(thr), x2: api.x(thr), y1: 0, y2: yb, stroke: "var(--text)", "stroke-width": 1.5, "stroke-dasharray": "5 3" }, api.g);
  }
  App.draw(pick);

  // ---------------------------------------------------------------- try a patient
  App.patientPanel("#patient-panel", {
    slug: "supervised", needsWatch: false,
    onResult(res, ctx) {
      const out = ctx.out;
      const grid = res.grid;
      const best = grid.find((g) => g.task === "PD_vs_HC" && g.input === (res.watch.available ? "clinical+pca" : "clinical") && g.model === (res.watch.available ? "RF" : "SVM"));
      out.innerHTML = `<div class="grid g-12"><div>${App.verdict(best.label, best.p, best.threshold, `<p class="muted" style="margin:8px 0 0;font-size:13px">headline model: ${best.model} on ${esc(IN(best.input))}, the best of its kind in cross-validation</p>`)}</div><div id="sup-grid"></div></div>`;
      const host = out.querySelector("#sup-grid");
      ["PD_vs_HC", "PD_vs_DD"].forEach((t) => {
        const rows = grid.filter((g) => g.task === t);
        host.insertAdjacentHTML("beforeend", `<p class="chart-title" style="margin-top:4px">${TASKN[t]} — the ${rows.length} classifiers that can run on this patient</p>
          <div class="table-wrap" style="margin-bottom:10px"><table><thead><tr><th>input</th>${MODELS.map((m) => `<th>${m}</th>`).join("")}</tr></thead><tbody>
          ${INPUTS.filter((i) => rows.some((r) => r.input === i)).map((i) => `<tr><td>${esc(IN(i))}</td>${MODELS.map((m) => { const r = rows.find((x) => x.input === i && x.model === m);
            return `<td style="min-width:130px">${App.pill(r.label)} <span class="faint" style="font-size:11.5px">${F.f2(r.p)}</span>${Charts.probbar(r.p, r.threshold)}</td>`; }).join("")}</tr>`).join("")}
          </tbody></table></div>`);
      });
      if (!res.watch.available) host.insertAdjacentHTML("beforeend", `<p class="notice">No smartwatch data: only the questionnaire classifiers ran.</p>`);
    },
  });
})();
