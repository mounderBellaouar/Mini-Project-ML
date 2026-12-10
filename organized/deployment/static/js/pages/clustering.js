(async function () {
  const { F, GROUP, esc, row } = Charts;
  const [D, C] = await Promise.all([App.data("clustering"), App.data("common")]);
  const K = D.profile.values.length;
  const CCOL = ["var(--c-4)", "var(--c-7)", "var(--c-5)"];
  // name the clusters by their mean symptom burden
  const burden = [...Array(K).keys()].map((k) => {
    const idx = D.cluster.map((c, i) => (c === k ? i : -1)).filter((i) => i >= 0);
    return idx.reduce((a, i) => a + D.nms_count[i], 0) / idx.length;
  });
  const rank = burden.map((b, k) => k).sort((a, b) => burden[a] - burden[b]);
  const BNAME = ["low symptom burden", "medium symptom burden", "high symptom burden"];
  const CNAME = (k) => `C${k + 1} · ${BNAME[rank.indexOf(k)]}`;
  const sizes = [...Array(K).keys()].map((k) => D.cluster.filter((c) => c === k).length);

  App.kpis([
    { v: String(K), l: "clusters (K-Medoids)", s: sizes.join(" / ") + " participants" },
    { v: F.f3(D.methods.kmedoids.silhouette), l: "silhouette", s: "on the Gower distance" },
    { v: F.f3(D.methods.kmedoids.ari), l: "ARI vs diagnosis", s: "agreement with PD / DD / HC" },
    { v: "469", l: "participants", s: "PD, HC and DD — no label used" },
  ]);

  App.draw(() => Charts.hbar(document.getElementById("c-groups"), {
    rows: ["PD", "DD", "HC"].map((g) => ({ label: { PD: "Parkinson's (PD)", DD: "other disorders (DD)", HC: "healthy (HC)" }[g], value: C.counts[g], color: GROUP[g] })),
    format: F.int, labelWidth: 150, valueName: "participants",
  }));

  // ---------------------------------------------------------------- results
  App.draw(() => {
    Charts.bar(document.getElementById("c-comp"), {
      categories: [...Array(K).keys()].map(CNAME), catName: "cluster",
      series: ["PD", "DD", "HC"].map((g) => ({ name: g, color: GROUP[g], values: D.composition[g] })),
      yFormat: F.int, yLabel: "participants", height: 270, valueLabels: true,
      tipExtra: (ci, si) => { const g = ["PD", "DD", "HC"][si]; return row("share of the cluster", F.pct(D.composition[g][ci] / sizes[ci])); },
    });
    const M = ["kmedoids", "complete", "average"], ML = { kmedoids: "K-Medoids (deployed)", complete: "complete linkage", average: "average linkage" };
    Charts.bar(document.getElementById("c-methods"), {
      categories: M.map((m) => ML[m]), catName: "method",
      series: [{ name: "silhouette", color: "var(--c-7)", values: M.map((m) => D.methods[m].silhouette) }, { name: "ARI vs diagnosis", color: "var(--c-4)", values: M.map((m) => D.methods[m].ari) }],
      yMin: 0, yFormat: F.f2, height: 270, valueLabels: true, tipExtra: (ci) => row("cluster sizes", D.methods[M[ci]].sizes.join(" / ")),
    });
  });
  const hiK = rank[2], loK = rank[0];
  const share = (k, g) => D.composition[g][k] / sizes[k];
  document.getElementById("r-cards").innerHTML = `
    <div class="card"><h3>${esc(CNAME(hiK))}</h3><div class="big">${F.pct(share(hiK, "PD"))}</div><div class="muted">are Parkinson's patients — ${F.f2(burden[hiK])} symptoms on average</div></div>
    <div class="card"><h3>${esc(CNAME(loK))}</h3><div class="big">${F.pct(share(loK, "HC"))}</div><div class="muted">are healthy controls — ${F.f2(burden[loK])} symptoms on average (${F.pct(C.counts.HC / 469)} in the whole data)</div></div>
    <div class="card"><h3>Reading</h3><div class="muted">The clusters follow the <b>number of non-motor symptoms</b> more than the diagnosis: a low ARI, but the symptom burden alone already separates many healthy people from PD.</div></div>`;

  // ---------------------------------------------------------------- explore: profile heatmap
  let sortBy = "spread";
  App.seg("#e-sort", [{ value: "spread", label: "difference between clusters" }, { value: "code", label: "question number" }], sortBy, (v) => { sortBy = v; drawProfile(); });
  function drawProfile() {
    const P = D.profile, n = P.nms.length;
    const order = [...Array(n).keys()];
    const spread = (j) => Math.max(...P.values.map((r) => r[j])) - Math.min(...P.values.map((r) => r[j]));
    if (sortBy === "spread") order.sort((a, b) => spread(b) - spread(a));
    const nmsText = Object.fromEntries(C.nms.map((q) => [q.code, q.text]));
    Charts.heatmap(document.getElementById("c-profile"), {
      rows: [...Array(K).keys()].map(CNAME), cols: order.map((j) => P.short[j]), values: P.values.map((r) => order.map((j) => r[j])),
      min: 0, max: 1, ramp: "blue", format: F.pct0, labelWidth: 200, colLabelHeight: 110, cellH: 34, showValues: true, scaleLabel: "share of the cluster answering yes",
      tip: (i, j, v) => `<b>${esc(P.short[order[j]])}</b><div class="faint" style="max-width:280px">${esc(nmsText[P.nms[order[j]]] || "")}</div>${row(CNAME(i), F.pct(v), CCOL[i])}${row("cluster mean age", F.f2(P.age[i]))}`,
    });
  }
  App.draw(drawProfile);

  // ---------------------------------------------------------------- unique: patient map
  let colorBy = "cluster", show = "all", star = null, selected = null;
  App.seg("#m-color", [{ value: "cluster", label: "cluster" }, { value: "group", label: "diagnosis" }, { value: "nms", label: "symptom count" }, { value: "age", label: "age" }], colorBy, (v) => { colorBy = v; drawMap(); });
  App.seg("#m-show", [{ value: "all", label: "all" }, { value: "PD", label: "PD" }, { value: "HC", label: "HC" }, { value: "DD", label: "DD" }], show, (v) => { show = v; drawMap(); });
  const maxN = Math.max(...D.nms_count), minA = Math.min(...D.age), maxA = Math.max(...D.age);
  function colorOf(i) {
    if (colorBy === "cluster") return CCOL[D.cluster[i]];
    if (colorBy === "group") return GROUP[D.group[i]];
    if (colorBy === "nms") return Charts.rampColor("blue", 0.15 + 0.85 * D.nms_count[i] / maxN);
    return Charts.rampColor("blue", 0.15 + 0.85 * (D.age[i] - minA) / (maxA - minA));
  }
  function legendItems() {
    if (colorBy === "cluster") return [...Array(K).keys()].map((k) => ({ name: CNAME(k), color: CCOL[k], shape: "dot" })).concat([{ name: "◆ medoid", color: "transparent", shape: "dot" }]);
    if (colorBy === "group") return ["PD", "HC", "DD"].map((g) => ({ name: g, color: GROUP[g], shape: "dot" }));
    const lab = colorBy === "nms" ? ["0 symptoms", `${maxN} symptoms`] : [`age ${minA}`, `age ${maxA}`];
    return [{ name: lab[0], color: Charts.rampColor("blue", 0.15), shape: "dot" }, { name: lab[1], color: Charts.rampColor("blue", 1), shape: "dot" }];
  }
  function drawMap() {
    const pts = D.ids.map((id, i) => {
      const hidden = show !== "all" && D.group[i] !== show;
      const med = D.medoids.includes(id);
      return { x: D.xy[i][0], y: D.xy[i][1], color: colorOf(i), r: med ? 7 : 4.2, hidden, opacity: hidden ? 0.08 : 0.85,
        shape: med ? "diamond" : "circle", stroke: med ? "var(--text)" : undefined, i,
        tip: `<b>participant ${id}</b>${row("diagnosis", `${D.group[i]} · ${esc(D.condition[i])}`, GROUP[D.group[i]])}${row("cluster", esc(CNAME(D.cluster[i])), CCOL[D.cluster[i]])}${row("age", D.age[i])}${row("symptoms", D.nms_count[i] + " / 30")}${med ? '<div class="faint">medoid of its cluster</div>' : ""}<div class="faint">click to read the answers</div>` };
    });
    const api = Charts.scatter(document.getElementById("c-map"), { points: pts, height: 430, legendItems: legendItems(), extra: star ? [{ x: star.xy[0], y: star.xy[1] }] : [], onClick: (p) => detail(p.i), xLabel: "MDS 1", yLabel: "MDS 2" });
    if (selected !== null) api.mark({ x: D.xy[selected][0], y: D.xy[selected][1], shape: "circle", r: 9, color: "transparent", stroke: "var(--text)", strokeWidth: 2 });
    if (star) api.mark({ x: star.xy[0], y: star.xy[1], color: CCOL[star.cluster], stroke: "var(--text)", strokeWidth: 1.5, label: "new patient", tip: `<b>new patient</b>${row("cluster", esc(CNAME(star.cluster)), CCOL[star.cluster])}` });
  }
  async function detail(i) {
    selected = i; drawMap();
    const box = document.getElementById("m-detail"), id = D.ids[i];
    box.innerHTML = `<h3>Participant ${id}</h3><span class="spinner dark"></span>`;
    try {
      const p = await App.getJSON(`/api/patient/${id}`);
      const yes = C.nms.filter((q) => p.clinical[q.code]);
      box.innerHTML = `<h3>Participant ${id} ${App.pill(D.group[i])}</h3><p class="muted" style="margin:0 0 6px">${esc(D.condition[i])} · ${p.clinical.age} y · ${esc(p.clinical.gender)}${p.clinical.appearance_in_kinship ? " · PD in the family" : ""}</p>
        <p style="margin:0 0 8px"><span class="chip"><i style="width:9px;height:9px;border-radius:50%;display:inline-block;background:${CCOL[D.cluster[i]]}"></i>${esc(CNAME(D.cluster[i]))}</span></p>
        <p class="chart-title">${yes.length} symptoms reported</p><div>${yes.map((q) => `<span class="item-chip" title="${esc(q.text)}">${esc(q.short)}</span>`).join("") || '<span class="muted">none</span>'}</div>`;
    } catch (e) { App.errorBox(box, e); }
  }
  App.draw(drawMap);

  // ---------------------------------------------------------------- try a patient
  App.patientPanel("#patient-panel", {
    slug: "clustering", needsWatch: false,
    onResult(res, ctx) {
      star = res; drawMap();
      const out = ctx.out;
      const G = (c) => (c === "Parkinson's" ? "PD" : c === "Healthy" ? "HC" : "DD");
      out.innerHTML = `<div class="grid g-12"><div class="verdict" style="border-left:5px solid ${CCOL[res.cluster]}"><div class="muted" style="font-size:13px">assigned to the nearest medoid</div>
          <div class="result-big"><span class="label" style="font-size:24px">${esc(CNAME(res.cluster))}</span></div>
          <p class="muted" style="margin:6px 0 0;font-size:13px">Diagnoses in this cluster: ${["PD", "DD", "HC"].map((g) => `${App.pill(g)} ${F.pct(share(res.cluster, g))}`).join(" ")}</p>
          <p class="muted" style="font-size:12.5px;margin-top:8px">The star is now on the patient map (section 4).</p></div>
        <div class="grid g2"><div><p class="chart-title">Gower distance to each medoid</p><div id="cl-dist"></div></div>
        <div><p class="chart-title">7 most similar participants</p><div class="table-wrap"><table><thead><tr><th>id</th><th>diagnosis</th><th>cluster</th><th class="num">distance</th></tr></thead><tbody>
        ${res.neighbours.map((n) => `<tr><td>${n.id}</td><td>${App.pill(G(n.condition))} <span class="faint">${esc(n.condition)}</span></td><td>C${n.cluster + 1}</td><td class="num">${F.f3(n.distance)}</td></tr>`).join("")}
        </tbody></table></div></div></div></div>`;
      Charts.hbar(out.querySelector("#cl-dist"), { rows: res.distances.map((d, k) => ({ label: `C${k + 1}`, value: d, color: CCOL[k], tip: `<b>${esc(CNAME(k))}</b>${row("distance", F.f3(d))}` })), format: F.f3, labelWidth: 40, min: 0, valueName: "distance" });
    },
  });
})();
