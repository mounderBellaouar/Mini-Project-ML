(async function () {
  const { F, GROUP, esc, row } = Charts;
  const D = await App.data("association");
  const N = D.groups.length;
  const base = { PD: 0, HC: 0, DD: 0 };
  D.groups.forEach((g) => base[g]++);
  const VL = { A: "A · questionnaire + watch summaries", B: "B · questionnaire + PCA tertiles" };
  const cvBest = (inp) => D.cv.filter((r) => r.input.startsWith(inp)).reduce((a, b) => (b.bal_acc_mean > a.bal_acc_mean ? b : a));
  const bA = cvBest("A"), bB = cvBest("B"), bC = cvBest("clinical");
  App.kpis([
    { v: F.pct(bA.bal_acc_mean), l: "rule classifier, version A", s: `top-${bA.top_k} rules · AUC ${F.f3(bA.roc_auc_mean)}` },
    { v: F.pct(bB.bal_acc_mean), l: "rule classifier, version B", s: `top-${bB.top_k} rules · AUC ${F.f3(bB.roc_auc_mean)}` },
    { v: F.pct(bC.bal_acc_mean), l: "questionnaire items only", s: `top-${bC.top_k} rules` },
    { v: (D.n_class_rules.A + D.n_class_rules.B).toLocaleString(), l: "class rules deployed", s: `${D.n_class_rules.A} (A) + ${D.n_class_rules.B} (B)` },
  ]);
  const isDx = (name) => name.startsWith("dx=");
  const groupOfItem = (name) => {
    if (isDx(name)) return "diagnosis";
    if (/^age|^male$|^female$|^family/.test(name)) return "background";
    if (name.startsWith("NMS burden")) return "symptom burden";
    if (name.includes("=")) return "smartwatch";
    return "symptoms (yes)";
  };

  // ---------------------------------------------------------------- data: prevalence
  let dver = "A";
  App.seg("#d-ver", [{ value: "A", label: "A" }, { value: "B", label: "B" }], dver, (v) => { dver = v; drawPrev(); });
  function drawPrev() {
    const P = D.prevalence[dver];
    const idx = P.items.map((it, i) => i).sort((a, b) => Math.abs(P.PD[b] - P.HC[b]) - Math.abs(P.PD[a] - P.HC[a])).slice(0, 12);
    Charts.bar(document.getElementById("c-prev"), {
      categories: idx.map((i) => P.items[i]), catName: "item",
      series: ["PD", "HC", "DD"].map((g) => ({ name: g, color: GROUP[g], values: idx.map((i) => P[g][i]) })),
      yMin: 0, yMax: 1, yFormat: F.pct0, height: 300, bottom: 70, yLabel: "share of the group",
    });
  }
  App.draw(drawPrev);

  // ---------------------------------------------------------------- results
  App.draw(() => {
    const inputs = [...new Set(D.cv.map((r) => r.input))];
    const col = (inp) => (inp.startsWith("A") ? "var(--c-7)" : inp.startsWith("B") ? "var(--c-5)" : "var(--c-4)");
    Charts.line(document.getElementById("c-topk"), {
      height: 280, series: inputs.map((inp) => ({ name: inp, color: col(inp), points: D.cv.filter((r) => r.input === inp).sort((a, b) => a.top_k - b.top_k).map((r) => [r.top_k, r.bal_acc_mean, r.bal_acc_mean - r.bal_acc_std, r.bal_acc_mean + r.bal_acc_std]) })),
      xLabel: "rules per class used for the score (top-k)", yLabel: "balanced accuracy", yFormat: F.pct0, xFormat: F.int, yMin: 0.6, yMax: 1, xName: "top-k =",
      xTicks: [...new Set(D.cv.map((r) => r.top_k))],
      tableColumns: [{ label: "input", key: "input" }, { label: "top-k", key: "top_k", num: true }, { label: "bal. acc", key: "bal_acc_mean", num: true, format: F.f3 }, { label: "sd", key: "bal_acc_std", num: true, format: F.f3 }, { label: "AUC", key: "roc_auc_mean", num: true, format: F.f3 }, { label: "recall PD", key: "recall_pd_mean", num: true, format: F.f3 }, { label: "recall HC", key: "recall_hc_mean", num: true, format: F.f3 }],
      tableRows: D.cv,
    });
  });
  document.getElementById("r-cards").innerHTML = `
    <div class="card"><h3>Interpretable, close to the black boxes</h3><p class="muted" style="margin:0">With version A the rule classifier reaches ${F.pct(bA.bal_acc_mean)}, against 89–92 % for the random forests — and each prediction is a short list of readable rules.</p></div>
    <div class="card"><h3>The watch adds little to the rules</h3><p class="muted" style="margin:0">Questionnaire items alone already give ${F.pct(bC.bal_acc_mean)}. The tertiles of the watch summaries or of the PCs are coarse, so they rarely beat the strong symptom items in confidence.</p></div>
    <div class="card"><h3>Healthy = "nothing"</h3><p class="muted" style="margin:0">PD rules are many and confident (smell loss, acting out dreams, constipation…). HC is mostly described by the <i>absence</i> of items: the only strong HC rule is "symptom burden 0–2".</p></div>`;

  // ---------------------------------------------------------------- explore
  let ever = "A", cons = "dx", minSup = 0.05, minConf = 0.5, minLift = 1.2;
  App.seg("#e-ver", [{ value: "A", label: VL.A }, { value: "B", label: VL.B }], ever, (v) => { ever = v; drawRules(); });
  App.seg("#e-cons", [{ value: "dx", label: "a diagnosis" }, { value: "dx=PD", label: "dx=PD" }, { value: "dx=HC", label: "dx=HC" }, { value: "dx=DD", label: "dx=DD" }, { value: "other", label: "another item" }], cons, (v) => { cons = v; drawRules(); });
  App.slider("#e-sup", { min: 0.05, max: 0.4, step: 0.01, value: minSup, label: "min support", format: F.pct0, onInput: (v) => { minSup = v; drawRules(); } });
  App.slider("#e-conf", { min: 0.3, max: 1, step: 0.01, value: minConf, label: "min confidence", format: F.pct0, onInput: (v) => { minConf = v; drawRules(); } });
  App.slider("#e-lift", { min: 1, max: 5, step: 0.05, value: minLift, label: "min lift", format: F.f2, onInput: (v) => { minLift = v; drawRules(); } });
  document.getElementById("e-q").addEventListener("input", () => drawRules());
  const consColor = (name) => (name === "dx=PD" ? GROUP.PD : name === "dx=HC" ? GROUP.HC : name === "dx=DD" ? GROUP.DD : "var(--neutral)");
  function drawRules() {
    const E = D.explorer[ever], it = E.items, q = document.getElementById("e-q").value.trim().toLowerCase();
    const R = E.rules.filter((r) => {
      const cn = it[r[1]];
      if (r[2] < minSup || r[3] < minConf || r[4] < minLift) return false;
      if (cons === "dx" && !isDx(cn)) return false;
      if (cons.startsWith("dx=") && cn !== cons) return false;
      if (cons === "other" && isDx(cn)) return false;
      if (q && !(r[0].map((i) => it[i]).join(" ").toLowerCase().includes(q) || cn.toLowerCase().includes(q))) return false;
      return true;
    }).sort((a, b) => b[4] - a[4]);
    document.getElementById("e-count").textContent = `${R.length.toLocaleString()} rules — support vs confidence (size = lift)`;
    const show = R.slice(0, 1500);
    Charts.scatter(document.getElementById("c-rules-sc"), {
      height: 360, xLabel: "support (share of participants)", yLabel: "confidence", tickFormat: F.f2,
      points: show.map((r) => ({ x: r[2], y: r[3], r: Math.min(9, 2.5 + r[4] * 1.1), color: consColor(it[r[1]]), opacity: 0.7,
        tip: `<b>if</b> ${r[0].map((i) => esc(it[i])).join(" & ")}<br><b>then</b> ${esc(it[r[1]])}${row("support", F.pct(r[2]))}${row("confidence", F.pct(r[3]))}${row("lift", F.f2(r[4]))}` })),
      legendItems: [{ name: "→ dx=PD", color: GROUP.PD, shape: "dot" }, { name: "→ dx=HC", color: GROUP.HC, shape: "dot" }, { name: "→ dx=DD", color: GROUP.DD, shape: "dot" }, { name: "→ another item", color: "var(--neutral)", shape: "dot" }],
      xDomain: [0, Math.max(0.1, ...show.map((r) => r[2])) * 1.05], yDomain: [Math.max(0, minConf - 0.03), 1.02],
    });
    document.getElementById("e-table").innerHTML = R.slice(0, 60).map((r) => `<tr><td style="white-space:normal">${r[0].map((i) => `<span class="item-chip">${esc(it[i])}</span>`).join("")}</td>
      <td>${isDx(it[r[1]]) ? App.pill(it[r[1]].slice(3)) : `<span class="item-chip">${esc(it[r[1]])}</span>`}</td><td class="num">${F.pct(r[2])}</td><td class="num">${F.pct(r[3])}</td><td class="num">${F.f2(r[4])}</td></tr>`).join("")
      || `<tr><td colspan="5" class="muted">No rule passes these filters — lower the thresholds.</td></tr>`;
  }
  App.draw(drawRules);

  // ---------------------------------------------------------------- unique: rule builder
  let bver = "A", sel = new Set(), target = "PD";
  App.seg("#b-ver", [{ value: "A", label: VL.A }, { value: "B", label: VL.B }], bver, (v) => { bver = v; sel = new Set(); drawBuilder(); });
  document.getElementById("b-clear").addEventListener("click", () => { sel = new Set(); drawBuilder(); });
  const TS = { A: D.transactions.A.map((t) => new Set(t)), B: D.transactions.B.map((t) => new Set(t)) };
  function matchSet(items) {
    const T = TS[bver], out = [];
    for (let i = 0; i < T.length; i++) { let ok = true; for (const x of items) if (!T[i].has(x)) { ok = false; break; } if (ok) out.push(i); }
    return out;
  }
  function stats(idx) { const c = { PD: 0, HC: 0, DD: 0 }; idx.forEach((i) => c[D.groups[i]]++); return c; }
  function drawBuilder() {
    const items = D.explorer[bver].items;
    const groups = {};
    items.forEach((name, i) => { if (isDx(name)) return; const g = groupOfItem(name); (groups[g] = groups[g] || []).push(i); });
    const host = document.getElementById("b-items");
    host.innerHTML = ["background", "symptom burden", "symptoms (yes)", "smartwatch"].filter((g) => groups[g]).map((g) => `<div class="item-group"><h4>${g}</h4>${groups[g].map((i) => `<button type="button" class="item-chip ${sel.has(i) ? "sel" : ""}" data-i="${i}">${esc(items[i])}</button>`).join("")}</div>`).join("");
    host.querySelectorAll("[data-i]").forEach((b) => b.addEventListener("click", () => { const i = +b.dataset.i; sel.has(i) ? sel.delete(i) : sel.add(i); drawBuilder(); }));
    const idx = matchSet([...sel]), c = stats(idx), n = idx.length;
    document.getElementById("b-sel").textContent = sel.size ? `if ${[...sel].map((i) => items[i]).join(" & ")}` : "no item selected: all participants";
    const res = document.getElementById("b-result");
    if (!n) { res.innerHTML = `<div class="notice">No participant has all these items. Remove one.</div>`; document.getElementById("b-next").innerHTML = ""; return; }
    res.innerHTML = `<div class="card"><div class="muted" style="font-size:13px">participants matching: <b>${n}</b> (support ${F.pct(n / N)})</div>
      <div class="table-wrap" style="margin-top:8px"><table><thead><tr><th>then</th><th class="num">count</th><th class="num">confidence</th><th class="num">lift</th><th style="width:40%"></th></tr></thead><tbody>
      ${["PD", "HC", "DD"].map((g) => `<tr data-t="${g}" style="cursor:pointer" class="${g === target ? "best" : ""}"><td>${App.pill(g)}</td><td class="num">${c[g]}</td><td class="num">${F.pct(c[g] / n)}</td><td class="num">${F.f2((c[g] / n) / (base[g] / N))}</td>
        <td><div class="probbar"><i style="width:${(c[g] / n) * 100}%;background:${GROUP[g]}"></i><b style="left:calc(${(base[g] / N) * 100}% - 1px)" title="share in all participants"></b></div></td></tr>`).join("")}
      </tbody></table></div><p class="chart-note">Marker = share in all participants (lift 1). Click a row to choose the target of the suggestions.</p></div>`;
    res.querySelectorAll("[data-t]").forEach((tr) => tr.addEventListener("click", () => { target = tr.dataset.t; drawBuilder(); }));
    document.getElementById("b-target").innerHTML = App.pill(target);
    // suggestions: the item that most increases the target's confidence (at least 8 participants left)
    const sug = [];
    items.forEach((name, i) => {
      if (isDx(name) || sel.has(i)) return;
      const m = idx.filter((p) => TS[bver][p].has(i));
      if (m.length < 8) return;
      const k = m.filter((p) => D.groups[p] === target).length;
      sug.push({ i, name, n: m.length, conf: k / m.length });
    });
    sug.sort((a, b) => b.conf - a.conf || b.n - a.n);
    const top = sug.slice(0, 6);
    if (!top.length) { document.getElementById("b-next").innerHTML = `<p class="muted">Too few participants left to suggest another item.</p>`; return; }
    Charts.hbar(document.getElementById("b-next"), {
      rows: top.map((s) => ({ label: "+ " + s.name, value: s.conf, color: GROUP[target], i: s.i, valueLabel: `${F.pct(s.conf)} · n=${s.n}`,
        tip: `<b>add "${esc(s.name)}"</b>${row("confidence → " + target, F.pct(s.conf), GROUP[target])}${row("participants left", s.n)}<div class="faint">click to add it</div>` })),
      min: 0, max: 1, format: F.pct0, labelWidth: 200, right: 92, onClick: (r) => { sel.add(r.i); drawBuilder(); },
    });
  }
  App.draw(drawBuilder);

  // ---------------------------------------------------------------- try a patient
  App.patientPanel("#patient-panel", {
    slug: "association", needsWatch: true,
    onResult(res, ctx) {
      const card = (v) => {
        const r = res[v];
        const rules = (cls) => (r.rules[cls] || []).map((x) => `<li><span class="muted">if</span> ${[].concat(x.if).map((a) => `<span class="item-chip">${esc(a)}</span>`).join("")} <span class="muted">→ ${cls}</span> <span class="faint" style="font-size:12px">conf ${F.pct(x.confidence)} · lift ${F.f2(x.lift)}</span></li>`).join("") || '<li class="muted">no matching rule</li>';
        return `<div class="card"><h3>${esc(VL[v])}</h3>${App.verdict(r.label, r.score, r.threshold)}
          <p class="chart-title" style="margin-top:10px">Items of this patient (${r.items.length})</p><div>${r.items.map((a) => `<span class="item-chip">${esc(a)}</span>`).join("")}</div>
          <p class="chart-title" style="margin-top:10px">Strongest PD rules that fire</p><ul style="padding-left:16px;margin:0">${rules("PD")}</ul>
          <p class="chart-title" style="margin-top:10px">Strongest HC rules that fire</p><ul style="padding-left:16px;margin:0">${rules("HC")}</ul>
          <p class="chart-note">${r.n_matching} class rules match this patient.</p></div>`;
      };
      ctx.out.innerHTML = `<div class="grid g2">${card("A")}${card("B")}</div>`;
    },
  });
})();
