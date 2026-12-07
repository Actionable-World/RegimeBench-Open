(function renderShell() {
  const base = document.body.dataset.base || "";
  const page = document.body.dataset.page || "leaderboard";

  const savedTheme = localStorage.getItem("rb_theme_v2");
  const initialTheme = savedTheme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", initialTheme);

  const navItems = [
    { id: "leaderboard", label: "Leaderboard", href: `${base}index.html` },
    { id: "methodology", label: "Methodology", href: `${base}methodology.html` },
    { id: "research", label: "Research & Posts", href: `${base}research.html` },
    { id: "use-cases", label: "Use Cases", href: `${base}use-cases.html` },
    { id: "roadmap", label: "Roadmap", href: `${base}roadmap.html` },
  ];

  const header = document.getElementById("site-header");
  if (header) {
    const linksHtml = navItems
      .map(
        (item) =>
          `<a href="${item.href}" class="${item.id === page ? "active" : ""}">${item.label}</a>`
      )
      .join("");
    header.innerHTML = `
      <div class="topbar">
        <div class="container topbar-inner">
          <a href="${base}index.html" class="brand">
            <span class="brand-mark">RB</span>
            <span>RegimeBench-Open</span>
            <span class="brand-sub">v0.1</span>
          </a>
          <nav class="nav-links" aria-label="Primary Navigation">
            ${linksHtml}
          </nav>
          <div class="nav-utils">
            <button type="button" class="cmdk-trigger" id="cmdk-open-btn" aria-label="Search leaderboard and posts">
              <span>Search…</span>
              <span class="cmdk-kbd">⌘K</span>
            </button>
            <button type="button" class="theme-toggle" id="theme-toggle-btn" title="Switch Light / Dark theme">
              <span id="theme-icon">${initialTheme === "dark" ? "☀ Light" : "☾ Dark"}</span>
            </button>
            <a class="gh-pill" href="https://github.com/Actionable-World/RegimeBench-Open" target="_blank" rel="noopener">GitHub ↗</a>
          </div>
        </div>
      </div>
    `;
  }

  const footer = document.getElementById("site-footer");
  if (footer) {
    footer.innerHTML = `
      <div class="footer">
        <div class="container" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
          <div>
            <strong>RegimeBench-Open</strong> · Created by <strong>Thomas &amp; Sean</strong> (Actionable-World) ·
            Apache-2.0 (Code) · CC-BY-4.0 (Datasets)
          </div>
          <div style="display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;">
            <a href="${base}index.html">Leaderboard</a>
            <a href="${base}research.html">Research &amp; Posts</a>
            <a href="${base}methodology.html">Methodology</a>
            <a href="https://github.com/Actionable-World/RegimeBench-Open" target="_blank" rel="noopener">GitHub ↗</a>
          </div>
        </div>
      </div>
    `;
  }

  const themeBtn = document.getElementById("theme-toggle-btn");
  const themeIcon = document.getElementById("theme-icon");
  if (themeBtn && themeIcon) {
    themeBtn.addEventListener("click", () => {
      const next =
        document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("rb_theme_v2", next);
      themeIcon.textContent = next === "dark" ? "☀ Light" : "☾ Dark";
    });
  }

  const backdrop = document.createElement("div");
  backdrop.className = "cmdk-backdrop hidden";
  backdrop.id = "cmdk-backdrop";
  backdrop.innerHTML = `
    <div class="cmdk-dialog" role="dialog" aria-modal="true" aria-label="Quick Search">
      <div class="cmdk-input-wrap">
        <span class="mono muted" style="font-size:13px;">&gt;_</span>
        <input class="cmdk-input" id="cmdk-input" type="text" placeholder="Search systems, tracks, or posts..." autocomplete="off" />
        <span class="cmdk-kbd">ESC</span>
      </div>
      <div class="cmdk-list" id="cmdk-list"></div>
    </div>
  `;
  document.body.appendChild(backdrop);

  const indexedItems = [
    ...navItems.map((n) => ({
      group: "Pages",
      title: n.label,
      sub: n.href,
      href: n.href,
    })),
  ];
  let fetchedExtra = false;

  async function hydrateSearchIndex() {
    if (fetchedExtra) return;
    fetchedExtra = true;
    try {
      const [lbRes, postsRes] = await Promise.all([
        fetch(`${base}data/leaderboard.json`).catch(() => null),
        fetch(`${base}data/posts.json`).catch(() => null),
      ]);
      if (lbRes && lbRes.ok) {
        const lb = await lbRes.json();
        for (const e of lb.entries || []) {
          indexedItems.push({
            group: "Verified Systems",
            title: e.metadata.name,
            sub: `${e.metadata.method_label} · Index ${e.composite_regime_index.toFixed(2)}`,
            href: `${base}index.html?model=${encodeURIComponent(e.metadata.submission_id)}`,
          });
        }
      }
      if (postsRes && postsRes.ok) {
        const posts = await postsRes.json();
        for (const p of posts.posts || []) {
          if (p.status !== "published") continue;
          indexedItems.push({
            group: "Research Posts",
            title: p.title,
            sub: `${p.category} · ${p.read_time}`,
            href: `${base}${p.href}`,
          });
        }
      }
    } catch {
      // Static page search remains available cleanly
    }
  }

  function renderResults(query) {
    const listEl = document.getElementById("cmdk-list");
    if (!listEl) return;
    const q = (query || "").trim().toLowerCase();
    const matches = indexedItems.filter(
      (it) =>
        !q ||
        it.title.toLowerCase().includes(q) ||
        it.sub.toLowerCase().includes(q) ||
        it.group.toLowerCase().includes(q)
    );
    if (!matches.length) {
      listEl.innerHTML = `<div class="muted" style="padding:18px;text-align:center;font-size:13px;">No matches found.</div>`;
      return;
    }
    const groups = new Map();
    for (const m of matches.slice(0, 14)) {
      if (!groups.has(m.group)) groups.set(m.group, []);
      groups.get(m.group).push(m);
    }
    let html = "";
    for (const [g, rows] of groups.entries()) {
      html += `<div class="cmdk-group-label">${g}</div>`;
      html += rows
        .map(
          (r) => `
          <button type="button" class="cmdk-item" data-href="${r.href}">
            <span>${r.title}</span>
            <span class="cmdk-item-sub">${r.sub}</span>
          </button>`
        )
        .join("");
    }
    listEl.innerHTML = html;
    listEl.querySelectorAll(".cmdk-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const href = btn.getAttribute("data-href");
        if (href) window.location.href = href;
      });
    });
  }

  async function openCmdk() {
    backdrop.classList.remove("hidden");
    const inp = document.getElementById("cmdk-input");
    if (inp) {
      inp.value = "";
      inp.focus();
    }
    await hydrateSearchIndex();
    renderResults(inp ? inp.value : "");
  }

  function closeCmdk() {
    backdrop.classList.add("hidden");
  }

  const openBtn = document.getElementById("cmdk-open-btn");
  if (openBtn) openBtn.addEventListener("click", openCmdk);
  backdrop.addEventListener("click", (ev) => {
    if (ev.target === backdrop) closeCmdk();
  });
  const cmdInput = document.getElementById("cmdk-input");
  if (cmdInput) {
    cmdInput.addEventListener("input", () => renderResults(cmdInput.value));
    cmdInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        const first = backdrop.querySelector(".cmdk-item");
        if (first) first.click();
      }
    });
  }
  document.addEventListener("keydown", (ev) => {
    if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
      ev.preventDefault();
      if (backdrop.classList.contains("hidden")) openCmdk();
      else closeCmdk();
    } else if (ev.key === "Escape" && !backdrop.classList.contains("hidden")) {
      closeCmdk();
    }
  });
})();
