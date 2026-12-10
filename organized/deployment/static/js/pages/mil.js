(async function () {
  const { F, GROUP, esc, row } = Charts;
  const D = await App.data("mil");
  const VC = { A: "var(--c-7)", B: "var(--c-5)" };
  const M = ["MIL · mean pooling", "MIL · max pooling", "MIL · top-6 pooling", "questionnaire only (LogReg)", "MIL top-6 + questionnaire (fusion)"];
  const cv = (v, m) => D.cv.find((r) => r.version === v && r.method === m);
  const fA = cv("A", M[4]), fB = cv("B", M[4]);
  App.kpis([
    { v: F.pct(fA.bal_acc_mean), l: "MIL + questionnaire, A", s: `AUC ${F.f3(fA.roc_auc_mean)}` },
    { v: F.pct(fB.bal_acc_mean), l: "MIL + questionnaire, B", s: `AUC ${F.f3(fB.roc_auc_mean)}` },
    { v: F.pct(cv("A", M[2]).bal_acc_mean), l: "MIL alone (top-6), A", s: "smartwatch only, bag labels" },
    { v: "9 940", l: "recordings scored", s: "355 patients × 28" },
  ]);

  // ---------------------------------------------------------------- results
  App.draw(() => Charts.bar(document.getElementById("c-res"), {
    categories: M, catName: "method",
    series: ["A", "B"].map((v) => ({ name: App.VLABEL[v], color: VC[v], values: M.map((m) => cv(v, m).bal_acc_mean), err: M.map((m) => cv(v, m).bal_acc_std) })),
    yMin: 0.5, yMax: 1, yFormat: F.pct0, yLabel: "balanced accuracy", height: 310, bottom: 64,
    tipExtra: (ci, si) => row("ROC-AUC", F.f3(cv(["A", "B"][si], M[ci]).roc_auc_mean)),
  }));
  document.getElementById("r-cards").innerHTML = `
    <div class="card"><h3>Explainable smartwatch model</h3><p class="muted" style="margin:0">Trained with one label per patient, it still scores each recording, so a doctor sees <i>which tasks</i> look parkinsonian.</p></div>
    <div class="card"><h3>Best with the questionnaire</h3><p class="muted" style="margin:0">Fusion adds ${((fA.bal_acc_mean - cv("A", M[3]).bal_acc_mean) * 100).toFixed(1)} points to the questionnaire model (A) and reaches AUC ${F.f3(fA.roc_auc_mean)} — on par with the best supervised model.</p></div>
    <div class="card"><h3>Pooling</h3><p class="muted" style="margin:0">Top-6 is best on the movement instances (A); on the noisier spectra (B) mean pooling wins. A single recording (max) is the weakest in both.</p></div>`;

  // ---------------------------------------------------------------- explore: task × wrist AUC
  let ever = "B";
  App.seg("#e-ver", [{ value: "A", label: "A · movement instances" }, { value: "B", label: "B · spectrum instances" }], ever, (v) => { ever = v; drawExplore(); });
  function drawExplore() {
    const T = D.task_auc[ever];
    const vals = T.flatMap((r) => [r.LeftWrist, r.RightWrist]);
    Charts.heatmap(document.getElementById("c-taskauc"), {
      rows: T.map((r) => r.task), cols: ["left wrist", "right wrist"], values: T.map((r) => [r.LeftWrist, r.RightWrist]),
      min: Math.min(...vals), max: Math.max(...vals), ramp: "orange", showValues: true, format: F.f2, labelWidth: 110, colLabelHeight: 26, rotate: 0, cellH: 24, scaleLabel: "AUC of one recording",
      tip: (i, j, v) => `<b>${esc(T[i].task)} · ${j ? "right" : "left"} wrist</b>${row("AUC (one recording)", F.f3(v))}`,
    });
    const rk = T.map((r) => ({ label: r.task, value: (r.LeftWrist + r.RightWrist) / 2 })).sort((a, b) => b.value - a.value);
    Charts.hbar(document.getElementById("c-taskrank"), { rows: rk.map((r, i) => ({ ...r, color: i < 4 ? "var(--c-2)" : "var(--neutral)" })), min: 0.5, max: 0.9, format: F.f2, labelWidth: 110, valueName: "mean AUC of both wrists", ticks: 4 });
  }
  App.draw(drawExplore);

  // ---------------------------------------------------------------- unique: patient heat-map
  let uver = "B", pool = "topk";
  const pidSel = document.getElementById("u-pid");
  const ids = D.oof.A.ids;
  const grp = (id) => (D.y[id] ? "PD" : "HC");
  pidSel.innerHTML = ["PD", "HC"].map((g) => `<optgroup label="${g}">${ids.filter((i) => grp(i) === g).map((i) => `<option value="${i}">${i} · ${g}</option>`).join("")}</optgroup>`).join("");
  App.seg("#u-ver", [{ value: "A", label: "A" }, { value: "B", label: "B" }], uver, (v) => { uver = v; drawU(); });
  App.seg("#u-pool", [{ value: "mean", label: "mean" }, { value: "max", label: "max" }, { value: "topk", label: "top-6" }], pool, (v) => { pool = v; drawU(); });
  pidSel.addEventListener("change", drawU);
  const rnd = (g) => { const c = ids.filter((i) => grp(i) === g); pidSel.value = c[Math.floor(Math.random() * c.length)]; drawU(); };
  document.getElementById("u-rpd").addEventListener("click", () => rnd("PD"));
  document.getElementById("u-rhc").addEventListener("click", () => rnd("HC"));
  const poolFn = (arr) => {
    const a = arr.filter((v) => v !== null && !isNaN(v)).sort((x, y) => y - x);
    if (!a.length) return null;
    if (pool === "max") return a[0];
    if (pool === "mean") return a.reduce((s, v) => s + v, 0) / a.length;
    const t = a.slice(0, 6); return t.reduce((s, v) => s + v, 0) / t.length;
  };
  const grid = (O, r) => D.tasks.map((t) => D.wrists.map((w) => { const j = O.cols.indexOf(`${t}|${w}`); return j < 0 ? null : r[j]; }));
  function heat(el, title, Mx, sel) {
    el.innerHTML = `<p class="chart-title">${title}</p><div></div>`;
    Charts.heatmap(el.lastChild, { rows: D.tasks, cols: ["left", "right"], values: Mx, min: 0, max: 1, center: 0.5, ramp: "div", showValues: true, format: F.f2, labelWidth: 100, colLabelHeight: 24, rotate: 0, cellH: 21, scale: !!sel, scaleLabel: "0 = HC-like · 1 = PD-like",
      selected: sel ? (i, j) => sel.has(i * 2 + j) : null,
      tip: (i, j, v) => `<b>${esc(D.tasks[i])} · ${D.wrists[j]}</b>${row("score", v === null ? "missing" : F.f3(v))}${sel && sel.has(i * 2 + j) ? '<div class="faint">among the highest (used by the pooling)</div>' : ""}` });
  }
  const bagCache = {};
  function bags(v) {
    const key = v + pool;
    if (!bagCache[key]) { const O = D.oof[v]; bagCache[key] = O.ids.map((id, i) => ({ id, s: poolFn(O.values[i]), y: D.y[id] })); }
    return bagCache[key];
  }
  function drawU() {
    const O = D.oof[uver], id = pidSel.value, i = O.ids.indexOf(id);
    const Mx = grid(O, O.values[i]);
    const flat = Mx.flat().map((v, k) => [v, k]).filter((p) => p[0] !== null).sort((a, b) => b[0] - a[0]);
    const top = new Set(pool === "topk" ? flat.slice(0, 6).map((p) => p[1]) : pool === "max" ? flat.slice(0, 1).map((p) => p[1]) : []);
    const mean = (g) => { const rows = O.ids.map((x, k) => (grp(x) === g ? O.values[k] : null)).filter(Boolean); return grid(O, O.cols.map((c, j) => rows.reduce((s, r) => s + (r[j] || 0), 0) / rows.length)); };
    heat(document.getElementById("c-u-pat"), `Patient ${id} ${App.pill(grp(id))}`, Mx, top);
    heat(document.getElementById("c-u-pd"), "Average PD patient", mean("PD"));
    heat(document.getElementById("c-u-hc"), "Average HC patient", mean("HC"));
    const B = bags(uver), me = B.find((b) => b.id === id);
    const n = 20, hist = (g) => { const h = new Array(n).fill(0), arr = B.filter((b) => b.y === g); arr.forEach((b) => { h[Math.min(n - 1, Math.floor(b.s * n))]++; }); return h.map((c, k) => [(k + 0.5) / n, c / arr.length]); };
    const api = Charts.line(document.getElementById("c-u-bags"), { height: 220, xMin: 0, xMax: 1, yMin: 0, series: [{ name: "PD patients", color: GROUP.PD, points: hist(1) }, { name: "HC patients", color: GROUP.HC, points: hist(0) }],
      xLabel: `pooled patient score (${pool === "topk" ? "top-6 mean" : pool}) — out of fold`, yFormat: F.pct0, xFormat: F.f2, xName: "score ≈" });
    Charts.s("line", { x1: api.x(me.s), x2: api.x(me.s), y1: 0, y2: api.y(0), stroke: "var(--text)", "stroke-width": 2 }, api.g);
    const t = Charts.s("text", { x: api.x(me.s) + 5, y: 12, style: "fill:var(--text);font-size:11.5px;font-weight:650" }, api.g); t.textContent = `patient ${id}`;
    const below = B.filter((b) => b.s < me.s).length / B.length;
    document.getElementById("u-info").innerHTML = `<div class="card"><h3>Patient ${id} ${App.pill(grp(id))}</h3><div class="big">${F.f3(me.s)}</div><div class="muted">pooled score; higher than ${F.pct(below)} of the 355 patients</div>
      <p class="muted" style="font-size:13px;margin-top:8px">Most PD-like recordings: ${flat.slice(0, 3).map((p) => `<b>${esc(D.tasks[Math.floor(p[1] / 2)])}</b> (${D.wrists[p[1] % 2].replace("Wrist", "")}) ${F.f2(p[0])}`).join(", ")}</p></div>`;
  }
  pidSel.value = ids.find((i) => grp(i) === "PD");
  App.draw(drawU);

  // ---------------------------------------------------------------- try a patient
  App.patientPanel("#patient-panel", {
    slug: "mil", needsWatch: true,
    onResult(res, ctx) {
      const card = (v) => {
        const r = res[v];
        return `<div class="card"><h3>${esc(App.VLABEL[v])}</h3>
          <p class="chart-title">MIL + questionnaire (fusion)</p>${App.verdict(r.fusion_label, r.fusion, r.fusion_threshold)}
          <div class="grid g2" style="gap:8px;margin-top:8px"><div><div class="muted" style="font-size:12px">smartwatch bag score (top-6) → ${r.label}</div><b>${F.f3(r.bag)}</b>${Charts.probbar(r.bag, r.threshold)}</div>
          <div><div class="muted" style="font-size:12px">questionnaire model</div><b>${F.f3(r.clinical)}</b>${Charts.probbar(r.clinical, 0.5)}</div></div>
          <div data-heat="${v}" style="margin-top:10px"></div></div>`;
      };
      ctx.out.innerHTML = `<div class="grid g2">${card("A")}${card("B")}</div>`;
      ["A", "B"].forEach((v) => {
        const inst = res[v].instances;
        const Mx = D.tasks.map((t) => D.wrists.map((w) => { const x = inst.find((q) => q.task === t && q.wrist === w); return x ? x.score : null; }));
        const flat = Mx.flat().map((x, k) => [x, k]).filter((p) => p[0] !== null).sort((a, b) => b[0] - a[0]);
        heat(ctx.out.querySelector(`[data-heat="${v}"]`), "Score of each recording (outlined = top-6)", Mx, new Set(flat.slice(0, 6).map((p) => p[1])));
      });
    },
  });
})();
