(async function () {
  const { F, GROUP, esc } = Charts;
  const c = await App.data("common");
  const board = c.leaderboard.filter((r) => r.bal_acc !== null);
  const best = board.reduce((a, b) => (b.bal_acc > a.bal_acc ? b : a), board[0]);
  App.kpis([
    { v: "469", l: "participants", s: `${c.counts.PD} PD · ${c.counts.HC} HC · ${c.counts.DD} DD` },
    { v: "28", l: "recordings / patient", s: "14 task segments × 2 wrists" },
    { v: "1064", l: "movement features (A)", s: "or 50 spectrum PCs (B)" },
    { v: "34", l: "questionnaire variables", s: "30 non-motor symptoms" },
    { v: F.pct(best.bal_acc), l: "best balanced accuracy", s: best.method },
  ]);

  const GROUP_OF = (cond) => (cond === "Parkinson's" ? "PD" : cond === "Healthy" ? "HC" : "DD");
  App.draw(() => {
    const rows = Object.entries(c.conditions).sort((a, b) => b[1] - a[1])
      .map(([k, v]) => ({ label: k, value: v, color: GROUP[GROUP_OF(k)], tip: `<b>${esc(k)}</b>${Charts.row("participants", v, GROUP[GROUP_OF(k)])}${Charts.row("group", GROUP_OF(k))}` }));
    Charts.hbar(document.getElementById("c-conditions"), { rows, format: F.int, labelWidth: 190, valueName: "participants" });
  });

  const INPUT_COLOR = (inp) => {
    const s = String(inp);
    if (s.includes("movement")) return "var(--c-7)";
    if (s.includes("pca")) return "var(--c-5)";
    if (s.startsWith("clinical")) return "var(--c-4)";
    return "var(--neutral)";
  };
  const INPUT_NAME = (inp) => (App.INPUT_LABEL[inp] || String(inp).replace(/^[AB] · /, ""));
  let mode = "best";
  App.seg("#lb-filter", [{ value: "best", label: "Best per model page" }, { value: "all", label: "All rows" }], mode, (v) => { mode = v; drawBoard(); });
  function drawBoard() {
    let rows = board.slice();
    if (mode === "best") {
      const top = {};
      rows.forEach((r) => { const k = r.page + "|" + r.input; if (!top[k] || r.bal_acc > top[k].bal_acc) top[k] = r; });
      rows = Object.values(top);
    }
    rows.sort((a, b) => b.bal_acc - a.bal_acc);
    const host = document.getElementById("c-leader");
    host.innerHTML = "";
    Charts.legend(host, [{ name: "questionnaire only", color: "var(--c-4)" }, { name: "A · questionnaire + movement", color: "var(--c-7)" },
      { name: "B · questionnaire + spectrum PCA", color: "var(--c-5)" }, { name: "smartwatch only", color: "var(--neutral)" }]);
    const box = document.createElement("div"); host.appendChild(box);
    Charts.hbar(box, {
      rows: rows.map((r) => ({ label: `${r.method} — ${INPUT_NAME(r.input)}`, value: r.bal_acc, err: r.std, color: INPUT_COLOR(r.input), page: r.page,
        valueLabel: F.pct(r.bal_acc),
        tip: `<b>${esc(r.method)}</b><div class="faint">${esc(r.paradigm)}</div>${Charts.row("data", esc(INPUT_NAME(r.input)))}${Charts.row("balanced accuracy", `${F.pct(r.bal_acc)} ± ${F.pct(r.std)}`, INPUT_COLOR(r.input))}${Charts.row("ROC-AUC", F.f3(r.auc))}<div class="faint" style="margin-top:4px">click to open the page</div>` })),
      min: 0.5, max: 1, format: F.pct0, labelWidth: Math.min(430, Math.max(240, box.clientWidth * 0.48)), rowH: 23, ref: 0.5, onClick: (r) => { location.href = "/model/" + r.page; },
    });
    Charts.tableView(host, [{ label: "paradigm", key: "paradigm" }, { label: "method", key: "method" }, { label: "data", key: (r) => INPUT_NAME(r.input) },
      { label: "bal. acc", key: "bal_acc", num: true, format: F.f3 }, { label: "sd", key: "std", num: true, format: F.f3 }, { label: "ROC-AUC", key: "auc", num: true, format: F.f3 }], rows);
  }
  App.draw(drawBoard);
})();
