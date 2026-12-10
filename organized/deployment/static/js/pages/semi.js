(async function () {
  const { F, GROUP, esc, row } = Charts;
  const D = await App.data("semi");
  const METHODS = ["supervised (labeled only)", "label propagation (k=3)", "label spreading", "self-training", "co-training"];
  const MC = { "supervised (labeled only)": "var(--neutral)", "label propagation (k=3)": "var(--c-7)", "label spreading": "var(--c-4)", "self-training": "var(--c-5)", "co-training": "var(--c-6)" };
  const get = (v, m, r) => D.cv.find((x) => x.version === v && x.method === m && Math.abs(x.ratio - r) < 1e-9);
  const gainAt = (v, m, r) => get(v, m, r).bal_acc_mean - get(v, "supervised (labeled only)", r).bal_acc_mean;
  App.kpis([
    { v: F.pct(get("A", "co-training", 0.1).bal_acc_mean), l: "co-training, 10 % labels (A)", s: `supervised alone ${F.pct(get("A", "supervised (labeled only)", 0.1).bal_acc_mean)}` },
    { v: F.pct(get("B", "co-training", 0.1).bal_acc_mean), l: "co-training, 10 % labels (B)", s: `supervised alone ${F.pct(get("B", "supervised (labeled only)", 0.1).bal_acc_mean)}` },
    { v: F.pct(get("A", "supervised (labeled only)", 1).bal_acc_mean), l: "all labels, version A", s: "upper bound of the same model" },
    { v: "160", l: "runs", s: "2 versions × (5 ratios × 3 seeds + all labels) × 5 folds" },
  ]);

  // ---------------------------------------------------------------- results
  let ver = "A", met = "bal_acc";
  App.seg("#r-ver", [{ value: "A", label: App.VLABEL.A }, { value: "B", label: App.VLABEL.B }], ver, (v) => { ver = v; drawRes(); drawExplore(); });
  App.seg("#r-met", [{ value: "bal_acc", label: "balanced accuracy" }, { value: "roc_auc", label: "ROC-AUC" }], met, (v) => { met = v; drawRes(); });
  function drawRes() {
    const full = get(ver, "supervised (labeled only)", 1);
    Charts.line(document.getElementById("c-curve"), {
      height: 300, xLog: true,
      series: METHODS.map((m) => ({ name: m, color: MC[m], dash: m.startsWith("supervised"), width: m.endsWith("training") ? 2.6 : 1.6,
        points: D.cv.filter((r) => r.version === ver && r.method === m && r.ratio < 1).sort((a, b) => a.ratio - b.ratio).map((r) => [r.ratio, r[met + "_mean"], r[met + "_mean"] - r[met + "_std"], r[met + "_mean"] + r[met + "_std"]]) })),
      xTicks: [0.05, 0.1, 0.2, 0.3, 0.5], xFormat: F.pct0, yFormat: met === "bal_acc" ? F.pct0 : F.f2, yMin: 0.4, yMax: 1, xLabel: "share of training labels kept (log scale)", yLabel: met === "bal_acc" ? "balanced accuracy" : "ROC-AUC", xName: "labels",
      refY: [{ value: full[met + "_mean"], label: `all labels: ${met === "bal_acc" ? F.pct(full[met + "_mean"]) : F.f3(full[met + "_mean"])}` }],
      tableColumns: [{ label: "method", key: "method" }, { label: "labels", key: "ratio", num: true, format: F.pct0 }, { label: "bal. acc", key: "bal_acc_mean", num: true, format: F.f3 }, { label: "sd", key: "bal_acc_std", num: true, format: F.f3 }, { label: "AUC", key: "roc_auc_mean", num: true, format: F.f3 }, { label: "recall PD", key: "recall_pd_mean", num: true, format: F.f3 }, { label: "recall HC", key: "recall_hc_mean", num: true, format: F.f3 }],
      tableRows: D.cv.filter((r) => r.version === ver),
    });
    const ratios = [0.05, 0.1, 0.2, 0.3, 0.5];
    const bestM = (r) => METHODS.slice(1).reduce((a, m) => (gainAt(ver, m, r) > gainAt(ver, a, r) ? m : a), "co-training");
    const lowR = ratios.filter((r) => r <= 0.2);
    const coWins = lowR.filter((r) => gainAt(ver, "co-training", r) > 0).length;
    document.getElementById("r-cards").innerHTML = ratios.slice(0, 3).map((r) => {
      const m = bestM(r), g = gainAt(ver, m, r);
      return `<div class="card"><h3>${F.pct0(r)} labels — best: ${esc(m)}</h3><div class="big">${F.pct(get(ver, m, r).bal_acc_mean)}</div><div class="muted">${g >= 0 ? "+" : ""}${(g * 100).toFixed(1)} points vs the supervised baseline (${F.pct(get(ver, "supervised (labeled only)", r).bal_acc_mean)})</div></div>`;
    }).join("") + `<div class="card"><h3>Co-training</h3><div class="muted">beats the supervised baseline in ${coWins} of the ${lowR.length} low-label settings (≤ 20 %) for version ${ver}.</div></div>`;
  }
  App.draw(drawRes);

  // ---------------------------------------------------------------- explore
  function drawExplore() {
    const R = D.rounds.filter((r) => r.version === ver);
    Charts.line(document.getElementById("c-rounds"), {
      height: 260, series: ["self-training", "co-training"].map((m) => ({ name: m, color: MC[m], points: R.filter((r) => r.method === m).map((r) => [r.round, r.pseudo_acc]) })),
      xLabel: "round", yLabel: "correct pseudo-labels", yFormat: F.pct0, xFormat: F.int, yMin: 0.5, yMax: 1, xName: "round", xTicks: [...new Set(R.map((r) => r.round))],
      tableColumns: [{ label: "method", key: "method" }, { label: "round", key: "round", num: true }, { label: "accuracy", key: "pseudo_acc", num: true, format: F.f3 }, { label: "added", key: "added", num: true, format: F.f2 }], tableRows: R,
    });
    const G = D.gain.filter((r) => r.version === ver && r.ratio < 1);
    const ms = ["label propagation (k=3)", "label spreading", "self-training", "co-training"];
    Charts.bar(document.getElementById("c-gain"), {
      categories: G.map((r) => F.pct0(r.ratio) + " labels"), catName: "labels",
      series: ms.map((m) => ({ name: m, color: MC[m], values: G.map((r) => r[m] * 100) })),
      yFormat: (v) => (v > 0 ? "+" : "") + v.toFixed(0), yMin: Math.min(-5, ...G.flatMap((r) => ms.map((m) => r[m] * 100))), height: 260, yLabel: "points vs supervised",
    });
  }
  App.draw(drawExplore);

  // ---------------------------------------------------------------- unique: iteration player
  let pm = "co", pv = "A", round = 0, timer = null;
  App.seg("#p-meth", [{ value: "self", label: "self-training" }, { value: "co", label: "co-training" }], pm, (v) => { pm = v; reset(); });
  App.seg("#p-ver", [{ value: "A", label: "A" }, { value: "B", label: "B" }], pv, (v) => { pv = v; reset(); });
  const playBtn = document.getElementById("p-play");
  const H = () => D.player[pv][pm];
  function stop() { if (timer) clearInterval(timer); timer = null; playBtn.textContent = "▶ Play"; }
  function reset() { stop(); round = 0; drawPlayer(); }
  function step() { if (round < H().length) { round++; drawPlayer(); } else stop(); }
  playBtn.addEventListener("click", () => {
    if (timer) { stop(); return; }
    if (round >= H().length) round = 0;
    playBtn.textContent = "❚❚ Pause"; step(); timer = setInterval(step, 900);
  });
  document.getElementById("p-step").addEventListener("click", () => { stop(); step(); });
  document.getElementById("p-reset").addEventListener("click", reset);
  document.getElementById("p-wrong").addEventListener("change", drawPlayer);
  function drawPlayer() {
    const P = D.player[pv], hist = H(), y = P.y;
    const lab = new Map(P.labeled.map((i, k) => [i, P.labeled_y[k]]));
    const pseudo = new Map();
    hist.slice(0, round).forEach((h, r) => h.idx.forEach((i, k) => pseudo.set(i, { label: h.label[k], view: h.view ? h.view[k] : 0, round: r + 1, newest: r + 1 === round })));
    const markWrong = document.getElementById("p-wrong").checked;
    const pts = P.xy.map((p, i) => {
      const t = y[i] ? "PD" : "HC";
      if (lab.has(i)) return { x: p[0], y: p[1], r: 6, color: "var(--surface)", stroke: lab.get(i) ? GROUP.PD : GROUP.HC, strokeWidth: 2.5, opacity: 1, tip: `<b>labeled patient</b>${row("diagnosis", t, GROUP[t])}` };
      const ps = pseudo.get(i);
      if (!ps) return { x: p[0], y: p[1], r: 3.2, color: "var(--neutral)", opacity: 0.45, tip: `<b>unlabeled</b><div class="faint">true: ${t} (hidden)</div>` };
      const pl = ps.label ? "PD" : "HC", wrong = (ps.label ? 1 : 0) !== y[i];
      return { x: p[0], y: p[1], r: ps.newest ? 5.5 : 4.5, shape: pm === "co" && ps.view === 0 ? "square" : "circle", color: GROUP[pl], opacity: ps.newest ? 1 : 0.8,
        stroke: wrong && markWrong ? "var(--critical)" : undefined, strokeWidth: wrong && markWrong ? 2.2 : 1.2,
        tip: `<b>pseudo-labeled at round ${ps.round}</b>${row("pseudo-label", pl, GROUP[pl])}${row("true (hidden)", t, GROUP[t])}${pm === "co" ? row("labeled by", ps.view === 0 ? "questionnaire view" : "smartwatch view") : ""}${wrong ? '<div style="color:var(--critical)">✗ wrong</div>' : '<div class="faint">✓ correct</div>'}` };
    });
    Charts.scatter(document.getElementById("c-player"), { points: pts, height: 420, xLabel: "PC 1", yLabel: "PC 2",
      legendItems: [{ name: "labeled PD / HC (outlined)", color: "transparent", shape: "dot" }, { name: "pseudo PD", color: GROUP.PD, shape: "dot" }, { name: "pseudo HC", color: GROUP.HC, shape: "dot" }, { name: "still unlabeled", color: "var(--neutral)", shape: "dot" }].concat(markWrong ? [{ name: "✗ wrong pseudo-label (red ring)", color: "var(--critical)", shape: "dot" }] : []) });
    const all = [...pseudo.entries()], nW = all.filter(([i, s]) => (s.label ? 1 : 0) !== y[i]).length;
    const byView = [0, 1].map((v) => all.filter(([, s]) => s.view === v).length);
    const lastAdded = round ? hist[round - 1] : null;
    const lastAcc = lastAdded && lastAdded.idx.length ? lastAdded.idx.filter((i, k) => (lastAdded.label[k] ? 1 : 0) === y[i]).length / lastAdded.idx.length : null;
    document.getElementById("p-stats").innerHTML = `<div class="card"><h3>Round ${round} / ${hist.length}</h3>
      <div class="grid g2" style="gap:8px;margin-top:8px">
        <div><div class="muted" style="font-size:12px">labeled</div><div class="big">${lab.size}</div></div>
        <div><div class="muted" style="font-size:12px">pseudo-labeled</div><div class="big">${all.length}</div></div>
        <div><div class="muted" style="font-size:12px">correct so far</div><div class="big">${all.length ? F.pct(1 - nW / all.length) : "–"}</div></div>
        <div><div class="muted" style="font-size:12px">this round</div><div class="big">${lastAcc === null ? "–" : F.pct(lastAcc)}</div></div>
      </div>
      ${pm === "co" ? `<p class="muted" style="font-size:13px;margin-top:8px">added by the questionnaire view: <b>${byView[0]}</b> · by the smartwatch view: <b>${byView[1]}</b></p>` : ""}
      <p class="muted" style="font-size:13px">still unlabeled: ${P.xy.length - lab.size - all.length}</p>
      <p class="chart-note">The first rounds add easy, almost always correct patients; later rounds reach the ambiguous middle and the accuracy drops — why the number of rounds is capped.</p></div>`;
  }
  App.draw(drawPlayer);

  // ---------------------------------------------------------------- try a patient
  App.patientPanel("#patient-panel", {
    slug: "semi", needsWatch: true,
    onResult(res, ctx) {
      const card = (v) => {
        const r = res[v];
        return `<div class="card"><h3>${esc(App.VLABEL[v])}</h3>
          <p class="chart-title">Co-training</p>${App.verdict(r.co.label, r.co.p, r.co.threshold)}
          <div class="grid g2" style="gap:8px;margin-top:8px"><div><div class="muted" style="font-size:12px">questionnaire view says</div><b>${F.f3(r.co.questionnaire_view)}</b>${Charts.probbar(r.co.questionnaire_view, r.co.threshold)}</div>
          <div><div class="muted" style="font-size:12px">smartwatch view says</div><b>${F.f3(r.co.smartwatch_view)}</b>${Charts.probbar(r.co.smartwatch_view, r.co.threshold)}</div></div>
          <p class="chart-title" style="margin-top:12px">Self-training</p>${App.verdict(r.self.label, r.self.p, r.self.threshold)}
          <p class="chart-note">Both trained with ${F.pct0(r.labeled_share)} of the diagnoses; the rest were pseudo-labeled.</p></div>`;
      };
      ctx.out.innerHTML = `<div class="grid g2">${card("A")}${card("B")}</div>`;
    },
  });
})();
