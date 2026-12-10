/* Shared front-end logic: data loading, theme, re-render on resize, small UI helpers and the
   "try a new patient" panel used by every model page. */
(function () {
  "use strict";
  const { h, esc, F } = Charts;
  const cache = {};

  async function getJSON(url) {
    if (!cache[url]) cache[url] = fetch(url).then(async (r) => {
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      return r.json();
    });
    return cache[url];
  }
  async function post(url, body, isForm) {
    const r = await fetch(url, isForm ? { method: "POST", body } : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    let js;
    try { js = await r.json(); } catch (e) { throw new Error(`server answered ${r.status}`); }
    if (!r.ok || js.error) throw new Error(js.error || `server answered ${r.status}`);
    return js;
  }
  const data = (name) => getJSON(`/static/data/${name}.json`);

  // ------------------------------------------------------------------ redraw registry (resize + theme)
  const drawers = [];
  function draw(fn) { drawers.push(fn); try { fn(); } catch (e) { console.error(e); } return fn; }
  function redrawAll() { drawers.forEach((fn) => { try { fn(); } catch (e) { console.error(e); } }); }
  let rt = null, lastW = window.innerWidth;
  window.addEventListener("resize", () => {
    if (Math.abs(window.innerWidth - lastW) < 30) return;
    lastW = window.innerWidth; clearTimeout(rt); rt = setTimeout(redrawAll, 180);
  });

  // ------------------------------------------------------------------ theme
  function applyTheme(t) {
    if (t === "light" || t === "dark") document.documentElement.dataset.theme = t;
    else delete document.documentElement.dataset.theme;
    const b = document.getElementById("theme-btn");
    if (b) b.textContent = t === "dark" ? "☾ Dark" : t === "light" ? "☀ Light" : "◐ System";
  }
  function initTheme() {
    let t = localStorage.getItem("pads-theme") || "system";
    applyTheme(t);
    const b = document.getElementById("theme-btn");
    if (b) b.addEventListener("click", () => {
      t = t === "system" ? "light" : t === "light" ? "dark" : "system";
      localStorage.setItem("pads-theme", t); applyTheme(t); redrawAll();
    });
    if (window.matchMedia) window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawAll);
  }

  // ------------------------------------------------------------------ small UI helpers
  const $ = (q, root) => (root || document).querySelector(q);
  function seg(host, options, value, onChange) {
    host = typeof host === "string" ? $(host) : host;
    host.innerHTML = ""; host.classList.add("seg");
    const btns = options.map((o) => {
      const opt = typeof o === "object" ? o : { value: o, label: o };
      const b = h("button", { type: "button", title: opt.title || "" }, host, esc(opt.label));
      b.dataset.v = String(opt.value);
      b.addEventListener("click", () => { set(opt.value); onChange(opt.value); });
      return b;
    });
    function set(v) { btns.forEach((b) => b.classList.toggle("on", b.dataset.v === String(v))); }
    set(value);
    return { set };
  }
  function slider(host, { min, max, step, value, format, onInput, label }) {
    host = typeof host === "string" ? $(host) : host;
    host.innerHTML = "";
    host.classList.add("control");
    if (label) h("span", {}, host, esc(label));
    const r = h("input", { type: "range", min, max, step, value }, host);
    const v = h("span", { class: "val" }, host, (format || String)(+value));
    r.addEventListener("input", () => { v.textContent = (format || String)(+r.value); onInput(+r.value); });
    return { input: r, set(x) { r.value = x; v.textContent = (format || String)(+x); } };
  }
  const pill = (g, text) => `<span class="pill ${g}">${esc(text || g)}</span>`;
  const VLABEL = { A: "A · clinical + movement features", B: "B · clinical + spectrum PCA" };
  const INPUT_LABEL = { clinical: "questionnaire", movement: "movement features", spectrum_pca: "spectrum PCA",
    "clinical+movement": "questionnaire + movement (A)", "clinical+pca": "questionnaire + PCA (B)" };
  function kpis(items) {
    const host = $("#kpis"); if (!host) return;
    host.innerHTML = items.map((k) => `<div class="kpi"><div class="v">${k.v}</div><div class="l">${esc(k.l)}</div>${k.s ? `<div class="s">${esc(k.s)}</div>` : ""}</div>`).join("");
  }
  function errorBox(host, e) { host.innerHTML = `<div class="error">⚠ ${esc(e.message || e)}</div>`; }
  function busy(btn, on, text) {
    if (on) { btn.dataset.t = btn.innerHTML; btn.disabled = true; btn.innerHTML = `<span class="spinner"></span> ${esc(text || "Working…")}`; }
    else { btn.disabled = false; if (btn.dataset.t) btn.innerHTML = btn.dataset.t; }
  }
  function verdict(label, p, thr, extra) {
    return `<div class="verdict ${label}"><div class="result-big"><span class="label">${label === "PD" ? "Parkinson's (PD)" : "Healthy control (HC)"}</span>
      <div style="flex:1;min-width:180px">${Charts.probbar(p, thr)}<div class="faint" style="font-size:12px;margin-top:4px">score ${F.f3(p)} · threshold ${F.f3(thr)}</div></div></div>${extra || ""}</div>`;
  }

  // ------------------------------------------------------------------ patient panel
  async function patientPanel(host, opts) {
    host = typeof host === "string" ? $(host) : host;
    const common = await data("common");
    const nms = common.nms;
    const state = { loaded: null, dirty: false, watch: "dataset", watchId: null, token: null, uploadInfo: null };

    host.innerHTML = `
      <div class="patient-panel">
        <div class="pp-box">
          <h3>① Questionnaire <span class="faint" style="font-weight:400;font-size:12.5px">background + 30 non-motor symptoms</span></h3>
          <div class="pp-row">
            <label>Start from <select data-f="load" style="max-width:240px"><option value="">— a dataset patient —</option></select></label>
            <button class="btn ghost small" data-a="rand-PD" type="button">Random PD</button>
            <button class="btn ghost small" data-a="rand-HC" type="button">Random HC</button>
            <button class="btn ghost small" data-a="clear" type="button">Blank form</button>
          </div>
          <div class="pp-row">
            <label>Age <input type="number" data-f="age" min="18" max="100" value="65" style="width:70px"></label>
            <label>Gender <select data-f="gender"><option value="male">male</option><option value="female">female</option></select></label>
            <label>Handedness <select data-f="handedness"><option value="right">right</option><option value="left">left</option></select></label>
            <label><input type="checkbox" data-f="appearance_in_kinship"> Parkinson's in the family</label>
          </div>
          <div class="pp-row" style="justify-content:space-between;margin-bottom:4px">
            <span class="muted" style="font-size:13px">Symptoms present (<b data-f="nmscount">0</b>/30) — hover for the full question</span>
            <span><button class="btn ghost small" data-a="all-off" type="button">none</button></span>
          </div>
          <div class="nms-grid">${nms.map((q) => `<label title="${esc(q.code)}: ${esc(q.text)}"><input type="checkbox" data-q="${q.code}"><span>${esc(q.short)}</span></label>`).join("")}</div>
        </div>
        <div class="pp-box">
          <h3>② Smartwatch recordings <span class="faint" style="font-weight:400;font-size:12.5px">${opts.needsWatch ? "needed by this model" : "optional for this model"}</span></h3>
          <label class="watch-opt" data-w="dataset"><div class="t"><input type="radio" name="w-${opts.slug}" value="dataset"> Recordings of a dataset patient</div>
            <div class="d">the 22 raw files of the PADS patient below go through the same preprocessing</div>
            <div class="body"><select data-f="watchid" style="max-width:240px"></select></div></label>
          <label class="watch-opt" data-w="upload"><div class="t"><input type="radio" name="w-${opts.slug}" value="upload"> Upload new recordings (.zip)</div>
            <div class="d">files named like <code>001_Relaxed_LeftWrist.txt</code> (Time, acc_x…gyr_z, 100 Hz). Samples:
              <a href="/samples/sample_PD_patient.zip">PD patient</a> · <a href="/samples/sample_HC_patient.zip">HC patient</a></div>
            <div class="body"><div class="drop" data-f="drop">Drop a .zip here or <a href="#" data-a="pick">choose a file</a><input type="file" accept=".zip" data-f="file" hidden></div>
              <div data-f="upinfo" style="margin-top:8px"></div></div></label>
          <label class="watch-opt" data-w="none"><div class="t"><input type="radio" name="w-${opts.slug}" value="none"> No smartwatch (questionnaire only)</div>
            <div class="d">${opts.needsWatch ? "this model cannot run without smartwatch data" : "only the questionnaire-based models will answer"}</div></label>
        </div>
      </div>
      <div class="pp-actions">
        <button class="btn" data-a="run" type="button">Classify this patient</button>
        <span class="muted" data-f="status" style="font-size:13px"></span>
      </div>
      <div class="pp-truth" data-f="truth"></div>
      <div class="pp-result" data-f="result"></div>`;

    const q = (sel) => host.querySelector(sel);
    const fld = (f) => q(`[data-f="${f}"]`);
    const sel = fld("load"), wsel = fld("watchid");
    const byGroup = { PD: [], HC: [], DD: [] };
    const opt = (p) => `<option value="${p.id}">${p.id} · ${p.group} (${esc(p.condition)})</option>`;
    common.patients.forEach((p) => byGroup[p.group] && byGroup[p.group].push(p));
    sel.innerHTML += ["PD", "HC", "DD"].map((g) => `<optgroup label="${g}">${byGroup[g].map(opt).join("")}</optgroup>`).join("");
    wsel.innerHTML = ["PD", "HC", "DD"].map((g) => `<optgroup label="${g}">${byGroup[g].map(opt).join("")}</optgroup>`).join("");

    function countNms() {
      const boxes = host.querySelectorAll("[data-q]");
      let n = 0;
      boxes.forEach((b) => { b.parentElement.classList.toggle("on", b.checked); if (b.checked) n++; });
      fld("nmscount").textContent = n;
    }
    function setWatch(w) {
      state.watch = w;
      host.querySelectorAll(".watch-opt").forEach((el) => el.classList.toggle("on", el.dataset.w === w));
      const r = host.querySelector(`input[type=radio][value="${w}"]`); if (r) r.checked = true;
      if (typeof showTruth === "function" && fld("truth")) showTruth();
    }
    function markDirty() { state.dirty = true; showTruth(); countNms(); }
    // the true diagnosis applies only to the unedited questionnaire AND this patient's own recordings (or none)
    const isTrue = () => state.loaded && !state.dirty && (state.watch === "none" || (state.watch === "dataset" && wsel.value === state.loaded.id));
    function showTruth() {
      const t = fld("truth");
      if (!state.loaded) { t.innerHTML = ""; return; }
      const p = state.loaded;
      t.innerHTML = !isTrue()
        ? `Questionnaire ${state.dirty ? "started from dataset patient <b>" + p.id + "</b> and edited" : "of dataset patient <b>" + p.id + "</b>"}${state.watch === "upload" ? " with the <b>uploaded</b> recordings" : state.watch === "dataset" && wsel.value !== p.id ? " with the recordings of patient <b>" + esc(wsel.value) + "</b>" : ""}: a new, hypothetical patient, so there is no true diagnosis to compare with.`
        : `Dataset patient <b>${p.id}</b> — true diagnosis ${pill(p.group)} <span class="faint">${esc(p.condition)}</span>. The deployed models were trained on all patients, so this one was seen in training (the CV results above are the honest numbers).`;
    }
    async function load(id) {
      if (!id) return;
      fld("status").textContent = "loading…";
      try {
        const p = await getJSON(`/api/patient/${id}`);
        const c = p.clinical;
        fld("age").value = c.age; fld("gender").value = c.gender; fld("handedness").value = c.handedness;
        fld("appearance_in_kinship").checked = !!c.appearance_in_kinship;
        host.querySelectorAll("[data-q]").forEach((b) => { b.checked = !!c[b.dataset.q]; });
        state.loaded = p; state.dirty = false; sel.value = id; wsel.value = id; state.watchId = id;
        if (state.watch !== "upload") setWatch("dataset");
        countNms(); showTruth(); fld("status").textContent = "";
      } catch (e) { fld("status").textContent = e.message; }
    }
    sel.addEventListener("change", () => load(sel.value));
    host.querySelector('[data-a="rand-PD"]').addEventListener("click", () => load(byGroup.PD[Math.floor(Math.random() * byGroup.PD.length)].id));
    host.querySelector('[data-a="rand-HC"]').addEventListener("click", () => load(byGroup.HC[Math.floor(Math.random() * byGroup.HC.length)].id));
    host.querySelector('[data-a="clear"]').addEventListener("click", () => {
      fld("age").value = 65; fld("gender").value = "male"; fld("handedness").value = "right"; fld("appearance_in_kinship").checked = false;
      host.querySelectorAll("[data-q]").forEach((b) => { b.checked = false; });
      state.loaded = null; sel.value = ""; setWatch(opts.needsWatch ? "dataset" : "none"); countNms(); showTruth();
    });
    host.querySelector('[data-a="all-off"]').addEventListener("click", () => { host.querySelectorAll("[data-q]").forEach((b) => { b.checked = false; }); markDirty(); });
    host.querySelectorAll("[data-q], [data-f=age], [data-f=gender], [data-f=handedness], [data-f=appearance_in_kinship]").forEach((el) => el.addEventListener("change", markDirty));
    host.querySelectorAll(".watch-opt").forEach((el) => el.addEventListener("click", (e) => { if (e.target.tagName !== "A") setWatch(el.dataset.w); }));
    wsel.addEventListener("change", () => { state.watchId = wsel.value; showTruth(); });

    // upload
    const drop = fld("drop"), file = fld("file");
    host.querySelector('[data-a="pick"]').addEventListener("click", (e) => { e.preventDefault(); file.click(); });
    ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });
    file.addEventListener("change", () => { if (file.files[0]) upload(file.files[0]); });
    async function upload(fileObj) {
      setWatch("upload");
      const info = fld("upinfo");
      info.innerHTML = `<span class="spinner dark"></span> reading and preprocessing ${esc(fileObj.name)}…`;
      const fd = new FormData(); fd.append("file", fileObj);
      try {
        const res = await post("/api/upload", fd, true);
        state.token = res.token; state.uploadInfo = res.info;
        showTruth();
        const inf = res.info;
        info.innerHTML = `<div class="notice">✓ <b>${esc(fileObj.name)}</b>: ${inf.files} files → ${inf.recordings}/28 recordings${inf.missing ? ` (${inf.missing} missing, filled with the population mean)` : ""}</div><div data-f="prev" style="margin-top:6px"></div>`;
        const pv = inf.preview;
        Charts.line(info.querySelector('[data-f="prev"]'), { height: 120, series: [{ name: "acc magnitude", color: "var(--c-1)", points: pv.t.map((t, i) => [t, pv.acc_mag[i]]), width: 1.2 }],
          markers: false, xLabel: `${pv.task} · ${pv.wrist} — filtered acceleration magnitude (s)`, yFormat: F.f2, xName: "t =", legend: false, margin: { b: 36, l: 44 } });
      } catch (e) { info.innerHTML = `<div class="error">⚠ ${esc(e.message)}</div>`; state.token = null; }
    }

    function payload() {
      const c = { age: +fld("age").value, gender: fld("gender").value, handedness: fld("handedness").value,
        appearance_in_kinship: fld("appearance_in_kinship").checked };
      host.querySelectorAll("[data-q]").forEach((b) => { c[b.dataset.q] = b.checked; });
      let watch = { type: "none" };
      if (state.watch === "dataset") watch = { type: "dataset", id: wsel.value };
      if (state.watch === "upload") watch = state.token ? { type: "upload", token: state.token } : { type: "none" };
      return { clinical: c, watch };
    }
    async function run() {
      const btn = host.querySelector('[data-a="run"]'), out = fld("result");
      if (state.watch === "upload" && !state.token) { out.innerHTML = `<div class="error">⚠ upload a .zip first (or pick another smartwatch option)</div>`; return; }
      if (opts.needsWatch && state.watch === "none") { out.innerHTML = `<div class="error">⚠ this model needs smartwatch data: choose a dataset patient's recordings or upload a .zip</div>`; return; }
      busy(btn, true, "Classifying…");
      try {
        const pl = payload();
        const res = await post(`/api/predict/${opts.slug}`, pl);
        if (res.error) throw new Error(res.error);
        out.innerHTML = "";
        opts.onResult(res, { payload: pl, out, truth: isTrue() ? state.loaded : null });
      } catch (e) { errorBox(out, e); }
      busy(btn, false);
    }
    host.querySelector('[data-a="run"]').addEventListener("click", run);
    setWatch(opts.needsWatch ? "dataset" : "dataset");
    wsel.value = byGroup.PD[0].id;
    // start with a real patient so the first click shows something meaningful
    await load(opts.startId || byGroup.PD[0].id);
    return { payload, run, load, state };
  }

  // ------------------------------------------------------------------ boot
  document.addEventListener("DOMContentLoaded", initTheme);
  window.App = { getJSON, post, data, draw, redrawAll, seg, slider, pill, kpis, errorBox, busy, verdict, patientPanel, $, VLABEL, INPUT_LABEL };
})();
