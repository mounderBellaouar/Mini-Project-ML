(async function () {
  const { F, GROUP, esc, row } = Charts;
  const D = await App.data("ssl");
  const REP = ["self-supervised embedding (32)", "PCA (32) on the same unlabeled pool", "raw standardised features"];
  const RC = { "self-supervised embedding (32)": "var(--c-6)", "PCA (32) on the same unlabeled pool": "var(--c-4)", "raw standardised features": "var(--neutral)" };
  const pr = (v, rep, r) => D.probe.find((x) => x.version === v && x.representation === rep && Math.abs(x.ratio - r) < 1e-9);
  const maxR2 = (v) => Math.max(...D.reconstruction[v]);
  App.kpis([
    { v: F.f2(maxR2("A")), l: "best R² of hidden values, A", s: "redundant movement features can be rebuilt" },
    { v: F.f2(maxR2("B")), l: "best R² of hidden values, B", s: "uncorrelated PCs cannot" },
    { v: F.pct(pr("B", REP[0], 0.1).bal_acc_mean), l: "probe on embedding, 10 % labels (B)", s: `PCA ${F.pct(pr("B", REP[1], 0.1).bal_acc_mean)} · raw ${F.pct(pr("B", REP[2], 0.1).bal_acc_mean)}` },
    { v: "469", l: "participants in pre-training", s: "incl. 114 DD, no label" },
  ]);

  // ---------------------------------------------------------------- results
  let ver = "B";
  App.seg("#r-ver", [{ value: "A", label: App.VLABEL.A }, { value: "B", label: App.VLABEL.B }], ver, (v) => { ver = v; drawRes(); });
  function drawRes() {
    Charts.line(document.getElementById("c-probe"), {
      height: 280, xLog: true,
      series: REP.map((rep) => ({ name: rep, color: RC[rep], dash: rep.startsWith("raw"), width: rep.startsWith("self") ? 2.6 : 1.8,
        points: D.probe.filter((r) => r.version === ver && r.representation === rep).sort((a, b) => a.ratio - b.ratio).map((r) => [r.ratio, r.bal_acc_mean, r.bal_acc_mean - r.bal_acc_std, r.bal_acc_mean + r.bal_acc_std]) })),
      xTicks: [...new Set(D.probe.map((r) => r.ratio))].sort((a, b) => a - b), xFormat: F.pct0, yFormat: F.pct0, yMin: 0.5, yMax: 1, xLabel: "share of labels for the probe (log scale)", yLabel: "balanced accuracy", xName: "labels",
      tableColumns: [{ label: "representation", key: "representation" }, { label: "labels", key: "ratio", num: true, format: F.pct0 }, { label: "bal. acc", key: "bal_acc_mean", num: true, format: F.f3 }, { label: "sd", key: "bal_acc_std", num: true, format: F.f3 }, { label: "AUC", key: "roc_auc_mean", num: true, format: F.f3 }],
      tableRows: D.probe.filter((r) => r.version === ver),
    });
    const R = D.reconstruction;
    Charts.bar(document.getElementById("c-rec"), {
      categories: R.ratios.map((r) => F.pct0(r) + " hidden"), catName: "mask ratio",
      series: [{ name: "A", color: "var(--c-7)", values: R.A }, { name: "B", color: "var(--c-5)", values: R.B }],
      yMin: Math.min(-0.35, ...R.B), yMax: 0.3, yFormat: F.f2, height: 280, valueLabels: true, yLabel: "R² (hidden values)",
    });
    const emb = (r) => pr(ver, REP[0], r).bal_acc_mean, pca = (r) => pr(ver, REP[1], r).bal_acc_mean, raw = (r) => pr(ver, REP[2], r).bal_acc_mean;
    document.getElementById("r-cards").innerHTML = `
      <div class="card"><h3>5 % labels</h3><div class="big">${F.pct(emb(0.05))}</div><div class="muted">embedding · PCA ${F.pct(pca(0.05))} · raw ${F.pct(raw(0.05))}</div></div>
      <div class="card"><h3>All labels</h3><div class="big">${F.pct(emb(1))}</div><div class="muted">embedding · PCA ${F.pct(pca(1))} · raw ${F.pct(raw(1))}</div></div>
      <div class="card"><h3>Why it does not win</h3><div class="muted">469 people are few for representation learning; the reconstruction loss is dominated by the many watch values while the diagnosis signal sits mostly in the questionnaire; and a linear PCA already captures the structure.</div></div>`;
  }
  App.draw(drawRes);

  // ---------------------------------------------------------------- explore
  let ever = "B", show = "all", star = null;
  App.seg("#e-ver", [{ value: "A", label: "A" }, { value: "B", label: "B" }], ever, (v) => { ever = v; drawEmb(); });
  App.seg("#e-show", [{ value: "all", label: "all" }, { value: "PD", label: "PD" }, { value: "HC", label: "HC" }, { value: "DD", label: "DD" }], show, (v) => { show = v; drawEmb(); });
  function drawEmb() {
    const E = D.embedding[ever];
    const api = Charts.scatter(document.getElementById("c-emb"), {
      height: 380, xLabel: "embedding PC 1", yLabel: "embedding PC 2", extra: star ? [{ x: star[ever].xy[0], y: star[ever].xy[1] }] : [],
      points: E.map((p, i) => { const hidden = show !== "all" && D.groups[i] !== show;
        return { x: p[0], y: p[1], color: GROUP[D.groups[i]], r: 4, hidden, opacity: hidden ? 0.07 : 0.8, tip: `<b>participant ${D.ids[i]}</b>${row("diagnosis", D.groups[i], GROUP[D.groups[i]])}` }; }),
      legendItems: ["PD", "HC", "DD"].map((g) => ({ name: g, color: GROUP[g], shape: "dot" })).concat(star ? [{ name: "★ new patient", color: "var(--text)", shape: "dot" }] : []),
    });
    if (star) api.mark({ x: star[ever].xy[0], y: star[ever].xy[1], color: "var(--text)", label: "new patient" });
    const C = D.cross_modal.slice().sort((a, b) => b[ever] - a[ever]);
    Charts.hbar(document.getElementById("c-cross"), { rows: C.map((r) => ({ label: r.name, value: r[ever], color: r[ever] >= 0.55 ? "var(--c-6)" : "var(--neutral)", tip: `<b>${esc(r.name)}</b> <span class="faint">${r.question}</span>${row("AUC from the watch only", F.f3(r[ever]))}` })),
      min: 0.4, max: 0.7, format: F.f2, labelWidth: 170, ref: 0.5, rowH: 18, valueName: "AUC" });
  }
  App.draw(drawEmb);

  // ---------------------------------------------------------------- try a patient (created first: section 4 reuses its patient)
  const panel = await App.patientPanel("#patient-panel", {
    slug: "ssl", needsWatch: true,
    onResult(res, ctx) {
      star = res; drawEmb();
      const card = (v) => {
        const r = res[v];
        return `<div class="card"><h3>${esc(App.VLABEL[v])}</h3>
          <p class="chart-title">Probe trained with 10 % of the labels</p>${App.verdict(r.probes["10%"].label, r.probes["10%"].p, r.probes["10%"].threshold)}
          <p class="chart-title" style="margin-top:10px">Probe trained with all labels</p>${App.verdict(r.probes["100%"].label, r.probes["100%"].p, r.probes["100%"].threshold)}
          <p class="chart-note">The ★ is now on the embedding map (section 3).</p></div>`;
      };
      ctx.out.innerHTML = `<div class="grid g2">${card("A")}${card("B")}</div>`;
    },
  });

  // ---------------------------------------------------------------- unique: mask & rebuild
  let uver = "B", mode = "random", ratio = 0.3, seed = 0;
  App.seg("#u-ver", [{ value: "A", label: "A" }, { value: "B", label: "B" }], uver, (v) => { uver = v; rebuild(); });
  App.seg("#u-mode", [{ value: "random", label: "random values" }, { value: "questionnaire", label: "the questionnaire" }, { value: "smartwatch", label: "the smartwatch" }], mode, (v) => { mode = v; document.getElementById("u-ratio").style.display = v === "random" ? "" : "none"; rebuild(); });
  App.slider("#u-ratio", { min: 0.05, max: 0.9, step: 0.05, value: ratio, label: "share hidden", format: F.pct0, onInput: (v) => { ratio = v; } });
  const btn = document.getElementById("u-run");
  btn.addEventListener("click", rebuild);
  document.getElementById("u-again").addEventListener("click", () => { seed++; rebuild(); });
  const VAL = { gender: ["female", "male"], handedness: ["left", "right"] };
  async function rebuild() {
    const pl = panel.payload();
    if (pl.watch.type === "none") { document.getElementById("u-sum").innerHTML = `<div class="error">⚠ choose smartwatch data for the patient in section 5 first</div>`; return; }
    App.busy(btn, true, "Rebuilding…");
    try {
      const res = await App.post("/api/ssl/reconstruct", Object.assign({}, pl, { version: uver, mode, ratio, seed }));
      drawRebuild(res);
    } catch (e) { App.errorBox(document.getElementById("u-sum"), e); }
    App.busy(btn, false);
  }
  function drawRebuild(res) {
    const better = res.mse_ae !== null && res.mse_mean !== null ? 1 - res.mse_ae / res.mse_mean : null;
    document.getElementById("u-sum").innerHTML = `<div class="grid g4" style="gap:8px">
      <div class="card"><div class="muted" style="font-size:12px">values hidden</div><div class="big">${res.n_masked}</div><div class="faint" style="font-size:12px">of ${res.n}</div></div>
      <div class="card"><div class="muted" style="font-size:12px">R² on hidden values</div><div class="big">${res.r2 === null ? "–" : F.f2(res.r2)}</div><div class="faint" style="font-size:12px">this patient</div></div>
      <div class="card"><div class="muted" style="font-size:12px">error: autoencoder / mean guess</div><div class="big">${res.mse_ae === null ? "–" : F.f2(res.mse_ae)} / ${res.mse_mean === null ? "–" : F.f2(res.mse_mean)}</div><div class="faint" style="font-size:12px">mean squared error, standardised</div></div>
      <div class="card"><div class="muted" style="font-size:12px">better than guessing the mean</div><div class="big">${better === null ? "–" : (better >= 0 ? "+" : "") + F.pct0(better)}</div></div></div>`;
    const W = res.watch.filter((w) => w.masked && w.truth !== null && w.rec !== null);
    document.getElementById("u-st").textContent = `Smartwatch values — true vs rebuilt (standardised, ${W.length} hidden${uver === "A" ? " among a sample of 120 features" : ""})`;
    const sc = document.getElementById("c-u-sc");
    if (W.length) {
      const lim = Math.max(2, ...W.map((w) => Math.min(6, Math.max(Math.abs(w.truth), Math.abs(w.rec))))) * 1.05;
      const api = Charts.scatter(sc, { height: 330, xLabel: "true value", yLabel: "rebuilt value", xDomain: [-lim, lim], yDomain: [-lim, lim],
        points: W.map((w) => ({ x: w.truth, y: w.rec, color: "var(--c-6)", r: 4.5, tip: `<b>${esc(w.name)}</b>${row("true", F.f2(w.truth))}${row("rebuilt", F.f2(w.rec))}` })) });
      Charts.s("line", { x1: api.x(-lim), y1: api.y(-lim), x2: api.x(lim), y2: api.y(lim), stroke: "var(--text-3)", "stroke-dasharray": "4 4" }, api.g);
      Charts.s("line", { x1: api.x(-lim), y1: api.y(0), x2: api.x(lim), y2: api.y(0), stroke: "var(--c-4)", "stroke-width": 1.5 }, api.g);
      Charts.legend(sc, [{ name: "perfect rebuild (diagonal)", color: "var(--text-3)", dash: true }, { name: "guessing the mean (0)", color: "var(--c-4)", dash: true }]);
    } else sc.innerHTML = `<p class="muted">No smartwatch value hidden in this mode.</p>`;
    const Q = res.clinical.filter((c) => c.masked);
    const shown = (c, v) => (c.name === "age" ? F.int(v) : VAL[c.name] ? VAL[c.name][v > 0.5 ? 1 : 0] : v > 0.5 ? "yes" : "no");
    document.getElementById("u-q").innerHTML = Q.length ? `<div class="table-wrap"><table><thead><tr><th>question</th><th>true</th><th style="min-width:150px">rebuilt</th></tr></thead><tbody>
      ${Q.map((c) => { const bin = c.name !== "age"; const rv = bin ? Math.max(0, Math.min(1, c.rec)) : c.rec;
        const ok = bin ? (c.truth > 0.5) === (rv > 0.5) : Math.abs(c.truth - c.rec) < 8;
        const mark = ok ? "✓" : '<span style="color:var(--critical)">✗</span>';
        return `<tr><td>${esc(c.name === "appearance_in_kinship" ? "family history" : c.short)}</td><td>${shown(c, c.truth)}</td><td>${bin ? `<b>${shown(c, rv)}</b> ${mark} <span class="faint" style="font-size:11.5px">${F.f2(rv)}</span><div class="probbar"><i style="width:${rv * 100}%;background:var(--c-6)"></i><b style="left:calc(50% - 1px)"></b></div>` : `${F.int(rv)} ${mark}`}</td></tr>`; }).join("")}
      </tbody></table></div><p class="chart-note">✓ when the rebuilt value falls on the right side of 0.5 (age: within 8 years).</p>` : `<p class="muted">No questionnaire value hidden in this mode.</p>`;
  }
  rebuild();
})();
