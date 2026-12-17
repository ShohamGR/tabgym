// The leaderboard table of the project page. The data is `window.LEADERBOARD`
// (`docs/build_leaderboard.py` writes it).
(function () {
  const rows = window.LEADERBOARD || [];
  const state = { kind: "semantic", task: "classification", sort: 32 };
  const table = document.getElementById("board");

  // Blue above 1000 and red below it, as in the table of the paper.
  function shade(elo) {
    const t = Math.max(-1, Math.min(1, (elo - 1000) / 500));
    const [r, g, b] = t >= 0 ? [31, 119, 180] : [214, 39, 40];
    return `rgba(${r}, ${g}, ${b}, ${(Math.abs(t) * 0.55).toFixed(3)})`;
  }

  function draw() {
    const cells = rows.filter((row) => row.kind === state.kind && row.task === state.task);
    const shots = [...new Set(cells.map((row) => row.k))].sort((a, b) => a - b);
    if (!shots.includes(state.sort)) state.sort = shots.includes(32) ? 32 : shots[0];
    const models = new Map();
    for (const row of cells) {
      if (!models.has(row.model)) models.set(row.model, { model: row.model, group: row.group, elo: {} });
      models.get(row.model).elo[row.k] = row.elo;
    }
    const sorted = [...models.values()].sort(
      (a, b) => (b.elo[state.sort] ?? -Infinity) - (a.elo[state.sort] ?? -Infinity)
    );
    const head = shots
      .map((k) => `<th class="sortable${k === state.sort ? " sorted" : ""}" data-k="${k}">k=${k}</th>`)
      .join("");
    const body = sorted
      .map((entry) => {
        const values = shots
          .map((k) => {
            const elo = entry.elo[k];
            return elo === undefined
              ? '<td class="empty">–</td>'
              : `<td style="background:${shade(elo)}">${elo}</td>`;
          })
          .join("");
        const ours = entry.model.startsWith("TG-") ? ' class="ours"' : "";
        return `<tr${ours}><td>${entry.model}</td><td class="group">${entry.group}</td>${values}</tr>`;
      })
      .join("");
    table.innerHTML = `<thead><tr><th>Model</th><th>Type</th>${head}</tr></thead><tbody>${body}</tbody>`;
  }

  for (const id of ["kind", "task"]) {
    document.getElementById(id).addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      state[id] = button.dataset.value;
      for (const other of button.parentElement.children) other.classList.toggle("active", other === button);
      draw();
    });
  }
  table.addEventListener("click", (event) => {
    const header = event.target.closest("th.sortable");
    if (!header) return;
    state.sort = Number(header.dataset.k);
    draw();
  });
  document.getElementById("copy").addEventListener("click", (event) => {
    navigator.clipboard.writeText(document.getElementById("bibtex").textContent);
    event.target.textContent = "Copied";
    setTimeout(() => (event.target.textContent = "Copy"), 1500);
  });
  // The star count of the repository, next to the Code button. It stays hidden
  // when GitHub gives no count (a private repository, or the rate limit).
  fetch("https://api.github.com/repos/ShohamGR/tabgym")
    .then((response) => (response.ok ? response.json() : null))
    .then((repo) => {
      if (!repo || typeof repo.stargazers_count !== "number") return;
      const stars = document.getElementById("stars");
      stars.textContent = `\u2605 ${repo.stargazers_count.toLocaleString()}`;
      stars.hidden = false;
    })
    .catch(() => {});
  draw();
})();
