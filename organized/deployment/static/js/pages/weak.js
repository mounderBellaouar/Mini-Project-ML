(async function () {
  const { F, GROUP, esc, row, s: svg } = Charts;
  const D = await App.data("weak");
  const WATCH = new Set(["rest_tremor", "asymmetry", "quiet_hands", "slow_movement"]);
  const ORDER = ["majority vote alone", "label model alone (Dawid-Skene)", "end model ← majority-vote labels", "end model ← Dawid-Skene labels", "fully supervised (true labels)"];
  const VC = { A: "var(--c-7)", B: "var(--c-5)" };
  const cv = (v, m) => D.cv.find((r) => r.version === v && r.method === m);
  App.kpis([
    { v: F.pct(cv("A", ORDER[3]).bal_acc_mean), l: "end model, version A", s: `fully supervised ${F.pct(cv("A", ORDER[4]).bal_acc_mean)}` },
    { v: F.pct(cv("B", ORDER[3]).bal_acc_mean), l: "end model, version B", s: `fully supervised ${F.pct(cv("B", ORDER[4]).bal_acc_mean)}` },
    { v: "0", l: "true labels used", s: "for the label and end models" },
    { v: String(D.lfs.A.length), l: "labeling functions (A)", s: `${D.lfs.B.length} for B` },
  ]);

  // ---------------------------------------------------------------- data table
  const SA = Object.fromEntries(D.summary.A.map((r) => [r.lf, r]));
  document.getElementById("lf-table").innerHTML = D.lfs.A.map((l) => {
    const r = SA[l.name];
    return `<tr><td><b>${esc(l.name)}</b> ${App.pill(r.polarity)}</td><td style="white-space:normal">${esc(l.rule)}</td><td>${WATCH.has(l.name) ? "smartwatch" : "questionnaire"}</td>
      <td class="num">${F.pct(r.coverage)}</td><td class="num">${F.pct(r.accuracy)} ${r.accuracy < 0.6 ? '<span class="faint">(weak)</span>' : ""}</td></tr>`;
  }).join("");

  // ---------------------------------------------------------------- results
  App.draw(() => {
    Charts.bar(document.getElementById("c-res"), {
      categories: ORDER, catName: "method", catLabel: (m) => m.replace("(Dawid-Skene)", "(DS)").replace("Dawid-Skene", "DS"),
      series: ["A", "B"].map((v) => ({ name: App.VLABEL[v], color: VC[v], values: ORDER.map((m) => cv(v, m).bal_acc_mean), err: ORDER.map((m) => cv(v, m).bal_acc_std) })),
      yMin: 0.5, yMax: 1, yFormat: F.pct0, yLabel: "balanced accuracy", height: 310, bottom: 64,
      tipExtra: (ci, si) => { const r = cv(["A", "B"][si], ORDER[ci]); return row("ROC-AUC", F.f3(r.roc_auc_mean)) + row("recall PD / HC", `${F.pct(r.recall_pd_mean)} / ${F.pct(r.recall_hc_mean)}`); },
    });
  });
  const gapA = cv("A", ORDER[4]).bal_acc_mean - cv("A", ORDER[3]).bal_acc_mean;
  document.getElementById("r-cards").innerHTML = `
    <div class="card"><h3>Close to supervised, with zero labels</h3><p class="muted" style="margin:0">On version A the end model trained on the label model's soft labels is only ${(gapA * 100).toFixed(1)} points below the same model trained on the true diagnoses.</p></div>
    <div class="card"><h3>Soft labels matter</h3><p class="muted" style="margin:0">Training on hard majority-vote labels collapses towards "everyone PD" (HC recall ${F.pct(cv("A", ORDER[2]).recall_hc_mean)}); the label model's probabilities keep the uncertainty.</p></div>
    <div class="card"><h3>The HC side is weak</h3><p class="muted" style="margin:0">PD functions are 78–100 % accurate; the HC ones ("young", "quiet hands") are near chance, so the label model under-estimates the PD share (0.54 instead of 0.78).</p></div>`;

  // ---------------------------------------------------------------- explore: barcode, weights, ablation
  let ever = "A";
  App.seg("#e-ver", [{ value: "A", label: App.VLABEL.A }, { value: "B", label: App.VLABEL.B }], ever, (v) => { ever = v; drawExplore(); });
  function drawBarcode() {
    const host = document.getElementById("c-barcode"); host.innerHTML = "";
    const L = D.votes[ever], y = D.y[ever], names = D.lfs[ever].map((l) => l.name);
    const net = (r) => r.filter((v) => v === 1).length - r.filter((v) => v === 0).length;
    const order = L.map((r, i) => i).sort((a, b) => (y[b] - y[a]) || (net(L[b]) - net(L[a])));
    const W = Math.max(300, host.clientWidth || 800), lw = 150, rh = 15, top = 22;
    const iw = W - lw - 8, cw = iw / order.length, H = top + names.length * rh + 6;
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H }, host);
    order.forEach((i, k) => svg("rect", { x: lw + k * cw, y: 4, width: Math.max(1, cw), height: 12, style: `fill:${y[i] ? GROUP.PD : GROUP.HC}` }, root));
    const t0 = svg("text", { x: lw - 8, y: 13, "text-anchor": "end", style: "fill:var(--text-2);font-size:11px" }, root); t0.textContent = "true diagnosis";
    names.forEach((n, j) => {
      const t = svg("text", { x: lw - 8, y: top + j * rh + rh / 2 + 4, "text-anchor": "end", style: "fill:var(--text);font-size:11.5px" }, root); t.textContent = n;
      order.forEach((i, k) => { const v = L[i][j]; if (v === -1) return; svg("rect", { x: lw + k * cw, y: top + j * rh + 1, width: Math.max(1, cw), height: rh - 2, style: `fill:${v === 1 ? GROUP.PD : GROUP.HC}` }, root); });
      svg("line", { x1: lw, x2: lw + iw, y1: top + j * rh + rh - 0.5, y2: top + j * rh + rh - 0.5, stroke: "var(--grid)" }, root);
    });
    const nPD = y.filter((v) => v === 1).length;
    svg("line", { x1: lw + nPD * cw, x2: lw + nPD * cw, y1: 2, y2: H, stroke: "var(--text)", "stroke-width": 1.5 }, root);
    const ov = svg("rect", { x: lw, y: 0, width: iw, height: H, fill: "transparent" }, root);
    const pt = root.createSVGPoint();
    ov.addEventListener("mousemove", (ev) => {
      pt.x = ev.clientX; pt.y = ev.clientY; const loc = pt.matrixTransform(root.getScreenCTM().inverse());
      const k = Math.min(order.length - 1, Math.max(0, Math.floor((loc.x - lw) / cw))), i = order[k];
      const votes = names.map((n, j) => (L[i][j] === -1 ? "" : `<div class="row"><span>${esc(n)}</span><b>${L[i][j] === 1 ? "PD" : "HC"}</b></div>`)).join("");
      Charts.showTip(`<b>patient #${i + 1}</b>${row("true", y[i] ? "PD" : "HC", y[i] ? GROUP.PD : GROUP.HC)}${votes || '<div class="faint">all functions abstain</div>'}`, ev);
    });
    ov.addEventListener("mouseleave", Charts.hideTip);
    Charts.legend(host, [{ name: "votes PD", color: GROUP.PD }, { name: "votes HC", color: GROUP.HC }, { name: "abstains (blank)", color: "var(--grid)" }, { name: "black line: PD patients left · HC right", color: "transparent" }]);
  }
  function drawExplore() {
    drawBarcode();
    const S = Object.fromEntries(D.summary[ever].map((r) => [r.lf, r]));
    const Wt = D.weights[ever];
    const rows = D.lfs[ever].map((l) => { const pol = S[l.name].polarity, w = pol === "PD" ? Wt[l.name].vote_PD : Wt[l.name].vote_HC;
      return { label: l.name, value: w, color: pol === "PD" ? GROUP.PD : GROUP.HC,
        tip: `<b>${esc(l.name)}</b><div class="faint" style="max-width:260px">${esc(l.rule)}</div>${row("log-likelihood ratio", F.f2(w))}${row("P(vote | PD)", F.pct(Wt[l.name]["P(vote|PD)"]))}${row("P(vote | HC)", F.pct(Wt[l.name]["P(vote|HC)"]))}${row("true accuracy", F.pct(S[l.name].accuracy))}` }; })
      .sort((a, b) => b.value - a.value);
    Charts.hbar(document.getElementById("c-weights"), { rows, format: F.f2, labelWidth: 140, valueName: "log-LR", ref: 0 });
    const A = D.ablation.filter((r) => r.version === ever && r.change !== null).sort((a, b) => a.change - b.change);
    Charts.hbar(document.getElementById("c-abl"), { rows: A.map((r) => ({ label: "− " + r["removed LF"], value: r.change * 100, color: r.change < 0 ? "var(--c-7)" : "var(--c-4)", valueLabel: (r.change >= 0 ? "+" : "") + (r.change * 100).toFixed(1),
      tip: `<b>without ${esc(r["removed LF"])}</b>${row("end-model bal. acc", F.pct(r.bal_acc))}${row("change", (r.change * 100).toFixed(1) + " points")}` })), format: (v) => v.toFixed(0), labelWidth: 150, valueName: "points", ref: 0 });
  }
  App.draw(drawExplore);

  // ---------------------------------------------------------------- unique: switchboard
  let uver = "A", on = {}, pending = null;
  const ref = {};
  const resetOn = () => { on = Object.fromEntries(D.lfs[uver].map((l) => [l.name, true])); };
  resetOn();
  App.seg("#u-ver", [{ value: "A", label: App.VLABEL.A }, { value: "B", label: App.VLABEL.B }], uver, (v) => { uver = v; resetOn(); drawSwitches(); run(); });
  document.getElementById("u-all").addEventListener("click", () => { resetOn(); drawSwitches(); run(); });
  document.getElementById("u-clin").addEventListener("click", () => { D.lfs[uver].forEach((l) => { on[l.name] = !WATCH.has(l.name); }); drawSwitches(); run(); });
  document.getElementById("u-watch").addEventListener("click", () => { D.lfs[uver].forEach((l) => { on[l.name] = WATCH.has(l.name); }); drawSwitches(); run(); });
  function drawSwitches() {
    const S = Object.fromEntries(D.summary[uver].map((r) => [r.lf, r]));
    const host = document.getElementById("u-switches");
    host.innerHTML = ["questionnaire", "smartwatch"].map((grp) => `<div class="item-group"><h4>${grp} functions</h4>${D.lfs[uver].filter((l) => WATCH.has(l.name) === (grp === "smartwatch")).map((l) =>
      `<label class="watch-opt ${on[l.name] ? "on" : ""}" style="margin-bottom:6px;padding:7px 10px"><div class="t"><input type="checkbox" data-lf="${l.name}" ${on[l.name] ? "checked" : ""}> ${esc(l.name)} ${App.pill(S[l.name].polarity)}<span class="faint" style="font-weight:400;font-size:12px;margin-left:auto">acc ${F.pct0(S[l.name].accuracy)} · cov ${F.pct0(S[l.name].coverage)}</span></div>
      <div class="d" style="margin-left:22px">${esc(l.rule)}</div></label>`).join("")}</div>`).join("");
    host.querySelectorAll("[data-lf]").forEach((c) => c.addEventListener("change", () => { on[c.dataset.lf] = c.checked; c.closest(".watch-opt").classList.toggle("on", c.checked); clearTimeout(pending); pending = setTimeout(run, 350); }));
  }
  async function run() {
    const names = Object.keys(on).filter((k) => on[k]);
    const out = document.getElementById("u-res");
    if (!names.length) { out.innerHTML = `<div class="notice">Switch on at least one labeling function.</div>`; return; }
    out.insertAdjacentHTML("afterbegin", `<div class="faint"><span class="spinner dark"></span> re-fitting on 5 folds…</div>`);
    try {
      if (!ref[uver]) ref[uver] = await App.post("/api/weak/run", { version: uver, lfs: D.lfs[uver].map((l) => l.name) });
      const res = names.length === D.lfs[uver].length ? ref[uver] : await App.post("/api/weak/run", { version: uver, lfs: names });
      drawRun(res, names.length);
    } catch (e) { App.errorBox(out, e); }
  }
  function drawRun(res, n) {
    const out = document.getElementById("u-res");
    const meth = ["majority vote", "label model", "end model"];
    const all = ref[uver], isAll = n === D.lfs[uver].length;
    const sup = cv(uver, ORDER[4]).bal_acc_mean;
    out.innerHTML = "<div></div>";
    Charts.bar(out.firstChild, {
      categories: meth, catName: "method",
      series: [{ name: isAll ? "all functions" : `your ${n} functions`, color: VC[uver], values: meth.map((m) => (res[m] ? res[m].bal_acc : null)) }].concat(!isAll ? [{ name: "all functions", color: "var(--neutral)", values: meth.map((m) => (all[m] ? all[m].bal_acc : null)) }] : []),
      yMin: 0.4, yMax: 1, yFormat: F.pct0, height: 260, valueLabels: true, ref: { value: sup, label: `fully supervised ${F.pct(sup)}` }, table: false,
      tipExtra: (ci, si) => { const r = (si === 0 ? res : all)[meth[ci]]; return r ? row("ROC-AUC", F.f3(r.roc_auc)) + row("recall PD / HC", `${F.pct(r.recall_pd)} / ${F.pct(r.recall_hc)}`) : ""; },
    });
    document.getElementById("u-note").innerHTML = `Coverage: <b>${F.pct(res.coverage)}</b> of the patients get at least one vote. ${res["end model"] ? "" : "The end model could not be trained (the label model gave a single class)."}`;
  }
  drawSwitches();
  run();

  // ---------------------------------------------------------------- try a patient
  App.patientPanel("#patient-panel", {
    slug: "weak", needsWatch: true,
    onResult(res, ctx) {
      const card = (v) => {
        const r = res[v];
        const ctxs = Object.entries(r.context).map(([k, x]) => `<span class="chip">${esc(k)} <b>${F.auto(x)}</b></span>`).join(" ");
        return `<div class="card"><h3>${esc(App.VLABEL[v])}</h3>${App.verdict(r.label, r.end_model, r.threshold, `<p class="muted" style="font-size:12.5px;margin:6px 0 0">end model (trained on soft labels) · label model alone says P(PD) = <b>${F.f3(r.label_model)}</b></p>`)}
          <p class="chart-title" style="margin-top:10px">Votes</p>
          <div class="table-wrap"><table><tbody>${r.votes.map((x) => `<tr><td>${esc(x.name)}</td><td style="white-space:normal" class="muted">${esc(x.rule)}</td><td>${x.vote === -1 ? '<span class="faint">abstains</span>' : App.pill(x.vote === 1 ? "PD" : "HC")}</td></tr>`).join("")}</tbody></table></div>
          <p class="chart-title" style="margin-top:10px">What the functions read</p><div style="display:flex;flex-wrap:wrap;gap:6px">${ctxs}</div></div>`;
      };
      ctx.out.innerHTML = `<div class="grid g2">${card("A")}${card("B")}</div>`;
    },
  });
})();
