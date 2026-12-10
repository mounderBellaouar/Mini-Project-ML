/* Small SVG chart kit (no external library).
   Every chart: thin marks, recessive grid, hover tooltip, colours from CSS variables (so the theme switch
   recolours them), and an optional table view. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";

  function s(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) if (attrs[k] !== null && attrs[k] !== undefined) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function h(tag, attrs, parent, html) {
    const e = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === "class") e.className = attrs[k];
      else if (attrs[k] !== null && attrs[k] !== undefined) e.setAttribute(k, attrs[k]);
    }
    if (html !== undefined) e.innerHTML = html;
    if (parent) parent.appendChild(e);
    return e;
  }
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  const F = {
    pct: (v) => (v === null || v === undefined || isNaN(v) ? "–" : (v * 100).toFixed(1) + "%"),
    pct0: (v) => (v === null || v === undefined || isNaN(v) ? "–" : Math.round(v * 100) + "%"),
    f2: (v) => (v === null || v === undefined || isNaN(v) ? "–" : (+v).toFixed(2)),
    f3: (v) => (v === null || v === undefined || isNaN(v) ? "–" : (+v).toFixed(3)),
    int: (v) => (v === null || v === undefined || isNaN(v) ? "–" : String(Math.round(v))),
    auto: (v) => {
      if (v === null || v === undefined || isNaN(v)) return "–";
      const a = Math.abs(v);
      if (a < 1e-9) return "0";
      const s = a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3);
      return s.includes(".") ? s.replace(/\.?0+$/, "") : s;   // 10.0 -> 10, 0.500 -> 0.5
    },
  };

  // ------------------------------------------------------------------ theme-aware colour ramps
  function isDark() {
    const t = document.documentElement.dataset.theme;
    if (t === "dark") return true;
    if (t === "light") return false;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  const RAMPS = {
    blue: { light: ["#eef4fc", "#c4dbf6", "#86b6ec", "#3f8ae0", "#1d5fb8", "#0d3a7a"],
            dark: ["#1a2431", "#1f3c63", "#2a5f9c", "#3d86d6", "#7db3ef", "#cfe3fa"] },
    orange: { light: ["#fdf0e8", "#fad0b5", "#f5a374", "#ee7433", "#c4521a", "#7f3510"],
              dark: ["#2a1d16", "#5a2f17", "#8f4419", "#cf5f1f", "#f08d55", "#fbd1b6"] },
    div: { light: ["#1d5fb8", "#86b6ec", "#e6e8eb", "#f5a374", "#c4521a"],
           dark: ["#7db3ef", "#2a5f9c", "#33373d", "#8f4419", "#f08d55"] },
  };
  const hex2rgb = (x) => [1, 3, 5].map((i) => parseInt(x.slice(i, i + 2), 16));
  function rampColor(name, t) {
    const stops = RAMPS[name][isDark() ? "dark" : "light"];
    t = Math.max(0, Math.min(1, isNaN(t) ? 0 : t));
    const p = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p)), f = p - i;
    const a = hex2rgb(stops[i]), b = hex2rgb(stops[i + 1]);
    return "rgb(" + a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",") + ")";
  }
  function inkOn(rgb) {
    const m = rgb.match(/\d+/g).map(Number);
    const L = (0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]) / 255;
    return L > 0.55 ? "#191919" : "#ffffff";
  }
  const GROUP = { PD: "var(--c-pd)", HC: "var(--c-hc)", DD: "var(--c-dd)" };
  const SERIES = ["var(--c-1)", "var(--c-2)", "var(--c-3)", "var(--c-4)", "var(--c-5)", "var(--c-6)", "var(--c-7)"];

  // ------------------------------------------------------------------ tooltip
  let tipEl = null;
  function tip() {
    if (!tipEl) { tipEl = h("div", { class: "tooltip", role: "status" }, document.body); }
    return tipEl;
  }
  function moveTip(ev) {
    const t = tip(), pad = 14;
    const r = t.getBoundingClientRect();
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - pad;
    t.style.left = Math.max(4, x) + "px"; t.style.top = Math.max(4, y) + "px";
  }
  function showTip(html, ev) { const t = tip(); t.innerHTML = html; t.style.display = "block"; moveTip(ev); }
  function hideTip() { if (tipEl) tipEl.style.display = "none"; }
  function bindTip(node, htmlFn) {
    node.addEventListener("mouseenter", (e) => showTip(htmlFn(), e));
    node.addEventListener("mousemove", moveTip);
    node.addEventListener("mouseleave", hideTip);
  }
  const row = (k, v, color) =>
    `<div class="row"><span>${color ? `<i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${color};margin-right:5px"></i>` : ""}${esc(k)}</span><b>${v}</b></div>`;

  // ------------------------------------------------------------------ scales & axes
  function niceTicks(min, max, n) {
    n = n || 5;
    if (min === max) { min -= 1; max += 1; }
    const step0 = (max - min) / n, mag = Math.pow(10, Math.floor(Math.log10(step0))), err = step0 / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const out = [];
    for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function lin(d0, d1, r0, r1) {
    const k = (r1 - r0) / (d1 - d0 || 1);
    const f = (v) => r0 + (v - d0) * k;
    f.inv = (p) => d0 + (p - r0) / k;
    return f;
  }
  function frame(el, H, margin) {
    el.innerHTML = "";
    el.classList.add("chart");
    const W = Math.max(260, Math.round(el.clientWidth || 600));
    const m = Object.assign({ t: 12, r: 16, b: 36, l: 48 }, margin || {});
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img" }, el);
    const g = s("g", { transform: `translate(${m.l},${m.t})` }, svg);
    return { svg, g, W, H, m, iw: W - m.l - m.r, ih: H - m.t - m.b };
  }
  function yAxis(g, y, ticks, iw, fmt, label, ih) {
    const ax = s("g", { class: "axis" }, g);
    ticks.forEach((t) => {
      s("line", { x1: 0, x2: iw, y1: y(t), y2: y(t), class: "gridline" }, ax);
      const tx = s("text", { x: -8, y: y(t), "text-anchor": "end", "dominant-baseline": "middle" }, ax);
      tx.textContent = fmt(t);
    });
    if (label) {
      const tl = s("text", { class: "axis-label", transform: `translate(${-40},${ih / 2}) rotate(-90)`, "text-anchor": "middle" }, ax);
      tl.textContent = label;
    }
    return ax;
  }
  function xAxis(g, x, ticks, ih, fmt, label, iw, grid) {
    const ax = s("g", { class: "axis" }, g);
    s("line", { x1: 0, x2: iw, y1: ih, y2: ih, class: "baseline" }, ax);
    ticks.forEach((t) => {
      if (grid) s("line", { x1: x(t), x2: x(t), y1: 0, y2: ih, class: "gridline" }, ax);
      const tx = s("text", { x: x(t), y: ih + 16, "text-anchor": "middle" }, ax);
      tx.textContent = fmt(t);
    });
    if (label) {
      const tl = s("text", { class: "axis-label", x: iw / 2, y: ih + 32, "text-anchor": "middle" }, ax);
      tl.textContent = label;
    }
    return ax;
  }
  // bar with 4px rounded data end (top for positive, bottom for negative), square at the baseline
  function barPath(x, y0, w, y1, r) {
    const up = y1 < y0, hgt = Math.abs(y1 - y0);
    r = Math.min(r === undefined ? 4 : r, w / 2, hgt);
    if (hgt < 0.5) return `M${x},${y0}h${w}`;
    if (up) return `M${x},${y0}V${y1 + r}Q${x},${y1} ${x + r},${y1}H${x + w - r}Q${x + w},${y1} ${x + w},${y1 + r}V${y0}Z`;
    return `M${x},${y0}V${y1 - r}Q${x},${y1} ${x + r},${y1}H${x + w - r}Q${x + w},${y1} ${x + w},${y1 - r}V${y0}Z`;
  }
  function hbarPath(x0, y, x1, hgt, r) {
    const right = x1 > x0, w = Math.abs(x1 - x0);
    r = Math.min(r === undefined ? 4 : r, hgt / 2, w);
    if (w < 0.5) return `M${x0},${y}v${hgt}`;
    if (right) return `M${x0},${y}H${x1 - r}Q${x1},${y} ${x1},${y + r}V${y + hgt - r}Q${x1},${y + hgt} ${x1 - r},${y + hgt}H${x0}Z`;
    return `M${x0},${y}H${x1 + r}Q${x1},${y} ${x1},${y + r}V${y + hgt - r}Q${x1},${y + hgt} ${x1 + r},${y + hgt}H${x0}Z`;
  }
  function wrapText(textEl, str, maxChars, lineH) {
    const words = String(str).split(/\s+/), lines = [];
    let cur = "";
    words.forEach((w) => {
      if ((cur + " " + w).trim().length > maxChars && cur) { lines.push(cur); cur = w; } else cur = (cur + " " + w).trim();
    });
    if (cur) lines.push(cur);
    const keep = lines.slice(0, 3);
    if (lines.length > 3) keep[2] = keep[2].slice(0, Math.max(3, maxChars - 1)) + "…";
    keep.forEach((l, i) => { const t = s("tspan", { x: textEl.getAttribute("x"), dy: i ? lineH : 0 }, textEl); t.textContent = l; });
  }

  // ------------------------------------------------------------------ legend & table view
  function legend(parent, items, opts) {
    const box = h("div", { class: "legend" }, null);
    items.forEach((it) => {
      const sp = h("span", { title: it.title || "" }, box, `<i class="${it.shape === "dot" ? "dot" : ""}" style="background:${it.color}${it.dash ? ";height:3px;border-radius:0" : ""}"></i>${esc(it.name)}`);
      if (it.onClick) { sp.style.cursor = "pointer"; sp.addEventListener("click", () => it.onClick(sp)); }
      if (it.off) sp.classList.add("off");
    });
    if (opts && opts.before) parent.insertBefore(box, opts.before); else parent.appendChild(box);
    return box;
  }
  function tableView(parent, columns, rows, summary) {
    const d = h("details", { class: "tableview" }, parent);
    h("summary", {}, d, summary || "Show the numbers as a table");
    const wrap = h("div", { class: "table-wrap scroll-y" }, d);
    const t = h("table", {}, wrap);
    const thead = h("thead", {}, t), tr = h("tr", {}, thead);
    columns.forEach((c) => h("th", { class: c.num ? "num" : "" }, tr, esc(c.label)));
    const tb = h("tbody", {}, t);
    rows.forEach((r) => {
      const rr = h("tr", {}, tb);
      columns.forEach((c) => {
        const v = typeof c.key === "function" ? c.key(r) : r[c.key];
        h("td", { class: c.num ? "num" : "" }, rr, c.html ? v : esc(c.format ? c.format(v) : v === null || v === undefined ? "–" : v));
      });
    });
    return d;
  }

  // ------------------------------------------------------------------ grouped vertical bars
  function bar(el, o) {
    const cats = o.categories, series = o.series;
    const host = el; host.innerHTML = "";
    if (series.length > 1 && o.legend !== false)
      legend(host, series.map((sr) => ({ name: sr.name, color: sr.color })));
    const box = h("div", {}, host);
    const H = o.height || 260;
    const fr = frame(box, H, Object.assign({ b: o.bottom || 54, l: o.left || 48 }, o.margin));
    host.classList.remove("chart");
    const { g, iw, ih } = fr;
    let vmax = o.yMax, vmin = o.yMin === undefined ? 0 : o.yMin;
    if (vmax === undefined) {
      vmax = -Infinity;
      series.forEach((sr) => sr.values.forEach((v, i) => { if (v !== null) vmax = Math.max(vmax, v + ((sr.err && sr.err[i]) || 0)); }));
      vmax = niceTicks(vmin, vmax, 5).slice(-1)[0];
    }
    const y = lin(vmin, vmax, ih, 0);
    const fmt = o.yFormat || F.auto;
    yAxis(g, y, niceTicks(vmin, vmax, o.yTicks || 5), iw, fmt, o.yLabel, ih);
    const gw = iw / cats.length, ns = series.length;
    const inner = gw * (ns > 1 ? 0.78 : 0.62);
    const bw = Math.max(3, Math.min(o.maxBar || 34, inner / ns - 2));
    const totalW = ns * bw + (ns - 1) * 2;
    const base = y(Math.max(vmin, 0));
    s("line", { x1: 0, x2: iw, y1: base, y2: base, class: "baseline" }, g);
    if (o.ref) {
      s("line", { x1: 0, x2: iw, y1: y(o.ref.value), y2: y(o.ref.value), stroke: "var(--text-2)", "stroke-dasharray": "4 4", "stroke-width": 1 }, g);
      const rt = s("text", { x: iw, y: y(o.ref.value) - 5, "text-anchor": "end", class: "axis-label", style: "fill:var(--text-2);font-size:11px" }, g);
      rt.textContent = o.ref.label;
    }
    const nodes = [];
    cats.forEach((c, ci) => {
      const x0 = ci * gw + (gw - totalW) / 2;
      series.forEach((sr, si) => {
        const v = sr.values[ci];
        if (v === null || v === undefined || isNaN(v)) return;
        const x = x0 + si * (bw + 2);
        const col = (sr.colors && sr.colors[ci]) || sr.color;
        const p = s("path", { d: barPath(x, base, bw, y(Math.max(vmin, v))), style: `fill:${col}` }, g);
        if (o.highlight && o.highlight(ci, si)) p.setAttribute("style", `fill:${col};stroke:var(--text);stroke-width:1.5`);
        nodes.push(p);
        const e = sr.err && sr.err[ci];
        if (e) {
          const cx = x + bw / 2;
          s("path", { d: `M${cx},${y(v - e)}V${y(Math.min(vmax, v + e))}M${cx - 3},${y(v - e)}h6M${cx - 3},${y(Math.min(vmax, v + e))}h6`, stroke: "var(--text-2)", "stroke-width": 1, fill: "none" }, g);
        }
        if (o.valueLabels) {
          const t = s("text", { x: x + bw / 2, y: y(v + (e || 0)) - 5, "text-anchor": "middle", style: "fill:var(--text);font-size:10.5px" }, g);
          t.textContent = fmt(v);
        }
        const hit = s("rect", { x: x - 1, y: 0, width: bw + 2, height: ih, fill: "transparent" }, g);
        bindTip(hit, () => `<b>${esc(c)}</b>${row(sr.name, fmt(v) + (e ? ` ± ${fmt(e)}` : ""), col)}${o.tipExtra ? o.tipExtra(ci, si) : ""}`);
        if (o.onClick) { hit.style.cursor = "pointer"; hit.addEventListener("click", () => o.onClick(ci, si)); }
      });
      const lt = s("text", { x: ci * gw + gw / 2, y: ih + 16, "text-anchor": "middle", class: "axis-label", style: "fill:var(--text-2);font-size:11px" }, g);
      wrapText(lt, o.catLabel ? o.catLabel(c) : c, Math.max(6, Math.floor(gw / 6.3)), 12);
    });
    if (o.table !== false)
      tableView(host, [{ label: o.catName || "", key: "c" }].concat(series.map((sr, si) => ({ label: sr.name, key: (r) => r.v[si], num: true, format: fmt }))),
        cats.map((c, ci) => ({ c: o.catLabel ? o.catLabel(c) : c, v: series.map((sr) => sr.values[ci]) })));
    return { nodes, y };
  }

  // ------------------------------------------------------------------ horizontal bars (ranked lists)
  function hbar(el, o) {
    const rows = o.rows;
    el.innerHTML = "";
    const rowH = o.rowH || 22, lw = o.labelWidth || 170;
    const H = rows.length * rowH + 30;
    const box = h("div", {}, el);
    const fr = frame(box, H, { l: lw, r: o.right || 56, t: 4, b: 26 });
    const { g, iw, ih } = fr;
    let vmin = o.min !== undefined ? o.min : Math.min(0, ...rows.map((r) => r.value));
    let vmax = o.max !== undefined ? o.max : Math.max(...rows.map((r) => r.value + (r.err || 0)));
    if (vmax <= vmin) vmax = vmin + 1;
    const x = lin(vmin, vmax, 0, iw);
    const fmt = o.format || F.auto;
    xAxis(g, x, niceTicks(vmin, vmax, o.ticks || 4), ih, fmt, o.xLabel, iw, true);
    const x0 = x(Math.max(vmin, Math.min(0, vmax)));
    if (o.ref !== undefined) s("line", { x1: x(o.ref), x2: x(o.ref), y1: 0, y2: ih, stroke: "var(--text-2)", "stroke-dasharray": "4 4" }, g);
    rows.forEach((r, i) => {
      const yy = i * rowH + 3, bh = rowH - 7;
      const col = r.color || o.color || "var(--c-1)";
      s("path", { d: hbarPath(x0, yy, x(r.value), bh), style: `fill:${col}` }, g);
      if (r.err) s("path", { d: `M${x(r.value - r.err)},${yy + bh / 2}H${x(Math.min(vmax, r.value + r.err))}`, stroke: "var(--text-2)", "stroke-width": 1 }, g);
      const lt = s("text", { x: -8, y: yy + bh / 2, "text-anchor": "end", "dominant-baseline": "middle", style: "fill:var(--text);font-size:12px" }, g);
      const lab = String(r.label);
      lt.textContent = lab.length > lw / 6.6 ? lab.slice(0, Math.floor(lw / 6.6) - 1) + "…" : lab;
      const vt = s("text", { x: Math.max(x(r.value), x0) + 6, y: yy + bh / 2, "dominant-baseline": "middle", style: "fill:var(--text-2);font-size:11px" }, g);
      vt.textContent = r.valueLabel || fmt(r.value);
      const hit = s("rect", { x: -lw, y: yy - 2, width: iw + lw, height: rowH, fill: "transparent" }, g);
      bindTip(hit, () => r.tip || `<b>${esc(r.label)}</b>${row(o.valueName || "value", fmt(r.value), col)}`);
      if (o.onClick) { hit.style.cursor = "pointer"; hit.addEventListener("click", () => o.onClick(r, i)); }
    });
    if (o.table) tableView(el, [{ label: o.labelName || "", key: "label" }, { label: o.valueName || "value", key: "value", num: true, format: fmt }], rows);
  }

  // ------------------------------------------------------------------ lines (+ crosshair)
  function line(el, o) {
    el.innerHTML = "";
    const series = o.series.filter((sr) => sr.points && sr.points.length);
    if (series.length > 1 && o.legend !== false)
      legend(el, series.map((sr) => ({ name: sr.name, color: sr.color, dash: !!sr.dash })));
    const box = h("div", {}, el);
    const fr = frame(box, o.height || 260, Object.assign({ b: 44, l: 52, r: o.right || 18 }, o.margin));
    const { g, iw, ih } = fr;
    const xs = [], ys = [];
    series.forEach((sr) => sr.points.forEach((p) => { xs.push(p[0]); ys.push(p[1]); if (p[2] !== undefined) { ys.push(p[2]); ys.push(p[3]); } }));
    const xMin = o.xMin !== undefined ? o.xMin : Math.min(...xs), xMax = o.xMax !== undefined ? o.xMax : Math.max(...xs);
    let yMin = o.yMin !== undefined ? o.yMin : Math.min(...ys), yMax = o.yMax !== undefined ? o.yMax : Math.max(...ys);
    if (o.yMin === undefined || o.yMax === undefined) { const t = niceTicks(yMin, yMax, 5); if (o.yMin === undefined) yMin = Math.min(yMin, t[0]); if (o.yMax === undefined) yMax = Math.max(yMax, t[t.length - 1]); }
    const xf = o.xLog ? (v) => Math.log(v) : (v) => v;
    const X = lin(xf(xMin), xf(xMax), 0, iw), x = (v) => X(xf(v));
    const y = lin(yMin, yMax, ih, 0);
    const yfmt = o.yFormat || F.auto, xfmt = o.xFormat || F.auto;
    yAxis(g, y, niceTicks(yMin, yMax, 5), iw, yfmt, o.yLabel, ih);
    xAxis(g, x, o.xTicks || niceTicks(xMin, xMax, 6), ih, xfmt, o.xLabel, iw, false);
    if (o.diagonal) s("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "var(--axis)", "stroke-dasharray": "4 4" }, g);
    (o.refY || []).forEach((r) => {
      s("line", { x1: 0, x2: iw, y1: y(r.value), y2: y(r.value), stroke: "var(--text-2)", "stroke-dasharray": "4 4" }, g);
      const t = s("text", { x: iw - 4, y: y(r.value) - 5, "text-anchor": "end", style: "fill:var(--text-2);font-size:11px" }, g);
      t.textContent = r.label;
    });
    series.forEach((sr) => {
      if (sr.points[0].length >= 4) {      // band [x, y, lo, hi]
        const top = sr.points.map((p) => `${x(p[0])},${y(p[3])}`), bot = sr.points.slice().reverse().map((p) => `${x(p[0])},${y(p[2])}`);
        s("polygon", { points: top.concat(bot).join(" "), style: `fill:${sr.color};opacity:.12` }, g);
      }
      const d = sr.points.map((p, i) => `${i ? "L" : "M"}${x(p[0])},${y(p[1])}`).join("");
      s("path", { d, fill: "none", style: `stroke:${sr.color}`, "stroke-width": sr.width || 2, "stroke-dasharray": sr.dash ? "5 4" : null, "stroke-linejoin": "round", "stroke-linecap": "round" }, g);
      if (o.markers !== false && sr.points.length <= 30)
        sr.points.forEach((p) => s("circle", { cx: x(p[0]), cy: y(p[1]), r: 3.5, style: `fill:${sr.color};stroke:var(--surface);stroke-width:1.5` }, g));
    });
    (o.marks || []).forEach((mk) => {
      s("circle", { cx: x(mk.x), cy: y(mk.y), r: mk.r || 6, style: `fill:${mk.color || "var(--text)"};stroke:var(--surface);stroke-width:2` }, g);
      if (mk.label) { const t = s("text", { x: x(mk.x) + 9, y: y(mk.y) + 4, style: "fill:var(--text);font-size:11.5px;font-weight:600" }, g); t.textContent = mk.label; }
    });
    // crosshair
    const cross = s("line", { y1: 0, y2: ih, stroke: "var(--text-3)", "stroke-width": 1, visibility: "hidden" }, g);
    const dots = series.map((sr) => s("circle", { r: 4.5, style: `fill:${sr.color};stroke:var(--surface);stroke-width:2`, visibility: "hidden" }, g));
    const ov = s("rect", { x: 0, y: 0, width: iw, height: ih, fill: "transparent" }, g);
    const pt = fr.svg.createSVGPoint();
    ov.addEventListener("mousemove", (ev) => {
      pt.x = ev.clientX; pt.y = ev.clientY;
      const loc = pt.matrixTransform(g.getScreenCTM().inverse());
      const xv = o.xLog ? Math.exp(X.inv(loc.x)) : X.inv(loc.x);
      let html = "", hx = null;
      series.forEach((sr, i) => {
        let best = sr.points[0];
        sr.points.forEach((p) => { if (Math.abs(p[0] - xv) < Math.abs(best[0] - xv)) best = p; });
        dots[i].setAttribute("cx", x(best[0])); dots[i].setAttribute("cy", y(best[1])); dots[i].setAttribute("visibility", "visible");
        if (hx === null) hx = best[0];
        html += row(sr.name + (o.showX ? ` @ ${xfmt(best[0])}` : ""), yfmt(best[1]) + (best[4] ? ` <span class="faint">${best[4]}</span>` : ""), sr.color);
      });
      cross.setAttribute("x1", x(hx)); cross.setAttribute("x2", x(hx)); cross.setAttribute("visibility", "visible");
      showTip(`<b>${esc(o.xName || "")} ${xfmt(hx)}</b>${html}`, ev);
    });
    ov.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); });
    if (o.onClick) ov.addEventListener("click", (ev) => { pt.x = ev.clientX; pt.y = ev.clientY; const loc = pt.matrixTransform(g.getScreenCTM().inverse()); o.onClick(o.xLog ? Math.exp(X.inv(loc.x)) : X.inv(loc.x), y.inv(loc.y)); });
    if (o.table !== false && o.tableRows) tableView(el, o.tableColumns, o.tableRows);
    return { x, y, g, svg: fr.svg };
  }

  // ------------------------------------------------------------------ scatter (nearest-point hover)
  function shape(g, kind, cx, cy, r, style) {
    if (kind === "star") {
      const pts = [];
      for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r * 0.45 : r; pts.push(`${cx + rr * Math.cos(a)},${cy + rr * Math.sin(a)}`); }
      return s("polygon", { points: pts.join(" "), style }, g);
    }
    if (kind === "diamond") return s("polygon", { points: `${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`, style }, g);
    if (kind === "square") return s("rect", { x: cx - r * 0.85, y: cy - r * 0.85, width: r * 1.7, height: r * 1.7, rx: 1.5, style }, g);
    return s("circle", { cx, cy, r, style }, g);
  }
  function scatter(el, o) {
    el.innerHTML = "";
    const pts = o.points;
    if (o.legendItems) legend(el, o.legendItems);
    const box = h("div", {}, el);
    const fr = frame(box, o.height || 380, Object.assign({ b: o.xLabel ? 42 : 24, l: o.yLabel ? 52 : 40, r: 16, t: 10 }, o.margin));
    const { g, iw, ih } = fr;
    const ext = (k) => {
      const v = pts.map((p) => p[k]).concat((o.extra || []).map((p) => p[k])).filter((q) => q !== null && !isNaN(q));
      let a = Math.min(...v), b = Math.max(...v); const pad = (b - a) * 0.05 || 1; return [a - pad, b + pad];
    };
    const [x0, x1] = o.xDomain || ext("x"), [y0, y1] = o.yDomain || ext("y");
    const x = lin(x0, x1, 0, iw), y = lin(y0, y1, ih, 0);
    const fmt = o.format || F.f2;
    yAxis(g, y, niceTicks(y0, y1, 5), iw, o.tickFormat || F.auto, o.yLabel, ih);
    xAxis(g, x, niceTicks(x0, x1, 6), ih, o.tickFormat || F.auto, o.xLabel, iw, false);
    const layer = s("g", {}, g);
    const nodes = pts.map((p) => {
      const n = shape(layer, p.shape || "circle", x(p.x), y(p.y), p.r || 4.5,
        `fill:${p.color};stroke:${p.stroke || "var(--surface)"};stroke-width:${p.strokeWidth || 1.2};opacity:${p.opacity === undefined ? 0.9 : p.opacity}`);
      return n;
    });
    const top = s("g", {}, g);
    const ring = s("circle", { r: 8, fill: "none", stroke: "var(--text)", "stroke-width": 1.5, visibility: "hidden" }, top);
    const ov = s("rect", { x: 0, y: 0, width: iw, height: ih, fill: "transparent" }, g);
    const pt = fr.svg.createSVGPoint();
    function nearest(ev) {
      pt.x = ev.clientX; pt.y = ev.clientY;
      const loc = pt.matrixTransform(g.getScreenCTM().inverse());
      let bi = -1, bd = 14 * 14;
      pts.forEach((p, i) => {
        if (p.hidden) return;
        const dx = x(p.x) - loc.x, dy = y(p.y) - loc.y, d = dx * dx + dy * dy;
        if (d < bd) { bd = d; bi = i; }
      });
      return bi;
    }
    ov.addEventListener("mousemove", (ev) => {
      const i = nearest(ev);
      if (i < 0) { hideTip(); ring.setAttribute("visibility", "hidden"); ov.style.cursor = "default"; return; }
      const p = pts[i];
      ring.setAttribute("cx", x(p.x)); ring.setAttribute("cy", y(p.y)); ring.setAttribute("visibility", "visible");
      ov.style.cursor = o.onClick ? "pointer" : "default";
      showTip(p.tip ? (typeof p.tip === "function" ? p.tip() : p.tip) : `${fmt(p.x)}, ${fmt(p.y)}`, ev);
    });
    ov.addEventListener("mouseleave", () => { hideTip(); ring.setAttribute("visibility", "hidden"); });
    if (o.onClick) ov.addEventListener("click", (ev) => { const i = nearest(ev); if (i >= 0) o.onClick(pts[i], i); });
    const api = {
      x, y, g, top, nodes,
      mark(m) {   // extra mark on top (new patient, medoid…)
        const n = shape(top, m.shape || "star", x(m.x), y(m.y), m.r || 11,
          `fill:${m.color || "var(--text)"};stroke:${m.stroke || "var(--surface)"};stroke-width:${m.strokeWidth || 2}`);
        if (m.label) {
          const t = s("text", { x: x(m.x) + (m.r || 11) + 4, y: y(m.y) + 4, style: "fill:var(--text);font-size:12px;font-weight:650;paint-order:stroke;stroke:var(--surface);stroke-width:3px" }, top);
          t.textContent = m.label;
        }
        if (m.tip) bindTip(n, () => m.tip);
        return n;
      },
      setStyle(i, st) { const n = nodes[i]; for (const k in st) n.style[k] = st[k]; },
      clearMarks() { while (top.childNodes.length > 1) top.removeChild(top.lastChild); },
    };
    return api;
  }

  // ------------------------------------------------------------------ heatmap
  function heatmap(el, o) {
    el.innerHTML = "";
    const R = o.rows, C = o.cols, V = o.values;
    const cw = o.cellW, chh = o.cellH || 22, lw = o.labelWidth || 120, top = o.colLabelHeight || 60;
    const box = h("div", {}, el);
    const W0 = Math.max(260, Math.round(el.clientWidth || 600));
    const cellW = cw || Math.max(14, Math.min(70, (W0 - lw - 20) / C.length));
    const H = top + R.length * chh + 8;
    const fr = frame(box, H, { l: lw, t: top, r: 10, b: 8 });
    const { g } = fr;
    let mn = o.min, mx = o.max;
    if (mn === undefined || mx === undefined) {
      const flat = V.flat().filter((v) => v !== null && !isNaN(v));
      if (mn === undefined) mn = Math.min(...flat);
      if (mx === undefined) mx = Math.max(...flat);
    }
    const ramp = o.ramp || "blue";
    const tOf = (v) => {
      if (ramp === "div") { const c = o.center === undefined ? (mn + mx) / 2 : o.center; return v < c ? 0.5 * (v - mn) / (c - mn || 1) : 0.5 + 0.5 * (v - c) / (mx - c || 1); }
      return (v - mn) / (mx - mn || 1);
    };
    const fmt = o.format || F.f2;
    C.forEach((c, j) => {
      const t = s("text", { transform: `translate(${j * cellW + cellW / 2},${-6}) rotate(${o.rotate === undefined ? -40 : o.rotate})`, "text-anchor": o.rotate === 0 ? "middle" : "start", style: "fill:var(--text-2);font-size:11px" }, g);
      t.textContent = o.colLabel ? o.colLabel(c) : c;
    });
    const cells = [];
    R.forEach((r, i) => {
      const t = s("text", { x: -8, y: i * chh + chh / 2, "text-anchor": "end", "dominant-baseline": "middle", style: "fill:var(--text);font-size:11.5px" }, g);
      t.textContent = o.rowLabel ? o.rowLabel(r) : r;
      C.forEach((c, j) => {
        const v = V[i][j];
        const missing = v === null || v === undefined || isNaN(v);
        const col = missing ? "var(--surface-2)" : rampColor(ramp, tOf(v));
        const rc = s("rect", { x: j * cellW + 1, y: i * chh + 1, width: cellW - 2, height: chh - 2, rx: 3, style: `fill:${col}` }, g);
        if (o.selected && o.selected(i, j)) rc.setAttribute("style", `fill:${col};stroke:var(--text);stroke-width:2`);
        cells.push(rc);
        if (o.showValues && !missing && cellW >= 30) {
          const tx = s("text", { x: j * cellW + cellW / 2, y: i * chh + chh / 2, "text-anchor": "middle", "dominant-baseline": "middle", style: `fill:${inkOn(col)};font-size:10.5px;pointer-events:none` }, g);
          tx.textContent = fmt(v);
        }
        bindTip(rc, () => (o.tip ? o.tip(i, j, v) : `<b>${esc(r)} · ${esc(c)}</b>${row("value", missing ? "missing" : fmt(v))}`));
        if (o.onClick) { rc.style.cursor = "pointer"; rc.addEventListener("click", () => o.onClick(i, j, v)); }
      });
    });
    if (o.scale !== false) {
      const sc = h("div", { class: "legend" }, el);
      const n = 6, sw = [];
      for (let k = 0; k <= n; k++) sw.push(`<i style="background:${rampColor(ramp, k / n)};border-radius:2px;width:18px"></i>`);
      sc.innerHTML = `<span>${fmt(mn)}</span><span style="gap:1px">${sw.join("")}</span><span>${fmt(mx)}</span>${o.scaleLabel ? `<span class="faint">${esc(o.scaleLabel)}</span>` : ""}`;
    }
    return { cells };
  }

  // ------------------------------------------------------------------ helpers for model pages
  function roc(scores, y) {
    const idx = scores.map((v, i) => i).sort((a, b) => scores[b] - scores[a]);
    const P = y.filter((v) => v === 1).length, N = y.length - P;
    let tp = 0, fp = 0, auc = 0, prevF = 0, prevT = 0;
    const pts = [[0, 0, null]];
    for (let k = 0; k < idx.length; k++) {
      const i = idx[k];
      if (y[i] === 1) tp++; else fp++;
      if (k === idx.length - 1 || scores[idx[k + 1]] !== scores[i]) {
        const fpr = fp / N, tpr = tp / P;
        auc += (fpr - prevF) * (tpr + prevT) / 2;
        prevF = fpr; prevT = tpr;
        pts.push([fpr, tpr, scores[i]]);
      }
    }
    return { points: pts, auc };
  }
  function probbar(p, thr, color) {
    const pc = Math.max(0, Math.min(1, p || 0)) * 100;
    return `<div class="probbar" title="score ${F.f3(p)} · threshold ${F.f3(thr)}"><i style="width:${pc}%;background:${color || (p >= thr ? GROUP.PD : GROUP.HC)}"></i>${thr !== undefined && thr !== null ? `<b style="left:calc(${thr * 100}% - 1px)"></b>` : ""}</div>`;
  }

  window.Charts = { bar, hbar, line, scatter, heatmap, legend, tableView, roc, probbar, rampColor, isDark, F, GROUP, SERIES, esc, h, s, showTip, hideTip, bindTip, row, niceTicks };
})();
