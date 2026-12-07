(function renderShell() {
  const page = document.body.dataset.page || "leaderboard";
  const navItems = [
    { id: "leaderboard", label: "Leaderboard", href: "index.html" },
    { id: "methodology", label: "Methodology", href: "methodology.html" },
    { id: "use-cases", label: "Use Cases", href: "use-cases.html" },
    { id: "roadmap", label: "Roadmap", href: "roadmap.html" },
    { id: "research", label: "Research Report", href: "research.html" },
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
          <a href="index.html" class="brand" style="text-decoration:none">
            <span class="brand-mark">RB</span>
            <span>RegimeBench-Open</span>
          </a>
          <nav class="nav-links" aria-label="Primary Navigation">
            ${linksHtml}
            <a href="https://github.com/Actionable-World/RegimeBench-Open" target="_blank" rel="noopener">GitHub ↗</a>
          </nav>
        </div>
      </div>
    `;
  }

  const footer = document.getElementById("site-footer");
  if (footer) {
    footer.innerHTML = `
      <div class="footer">
        <div class="container" style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;">
          <div>
            <strong>RegimeBench-Open</strong> · Created by <strong>wenqingyu</strong> &amp; <strong>Sean</strong> (Actionable-World) ·
            Code: Apache-2.0 · Datasets &amp; Ledgers: CC-BY-4.0
          </div>
          <div class="mono">
            24/7 Crypto + Tokenized US Stocks · Zero-Leakage Replay-DeID &amp; Live-Commit
          </div>
        </div>
      </div>
    `;
  }
})();
