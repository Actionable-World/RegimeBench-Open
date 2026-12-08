(function initLeaderboard() {
  const METHOD_COLORS = {
    non_llm_algorithm: "#059669",
    non_llm_baseline: "#64748B",
    open_harness: "#4F46E5",
    closed_harness: "#E11D48",
    fair_prompt_model: "#0284C7",
    zero_shot_model: "#D97706",
    fine_tuned_model: "#7C3AED",
  };

  const params = new URLSearchParams(window.location.search);
  const initialModel = params.get("model");
  const initialMode = params.get("mode");

  const state = {
    data: null,
    replayData: null,
    microData: null,
    mode: initialMode === "micro" ? "micro" : "replay",
    cat: "all",
    mt: "all",
    track: "composite",
    hz: "combined",
    search: "",
    chartTab: "bars",
    selectedId: initialModel || null,
    compareId: null,
    sortKey: "index",
    sortAsc: false,
  };

  function syncHorizonTabs() {
    const host = document.getElementById("horizon-tabs");
    if (!host) return;
    const btns =
      state.mode === "micro"
        ? [
            { hz: "combined", label: "5m + 30m + 1h" },
            { hz: "1h", label: "1h" },
            { hz: "30m", label: "30m" },
            { hz: "5m", label: "5m" },
          ]
        : [
            { hz: "combined", label: "4h + 24h" },
            { hz: "4h", label: "4h" },
            { hz: "24h", label: "24h" },
          ];
    host.innerHTML = btns
      .map(
        (b) =>
          `<button type="button" class="filter-btn ${state.hz === b.hz ? "active" : ""}" data-hz="${b.hz}">${b.label}</button>`
      )
      .join("");
  }

  function matchingSlices(entry) {
    return (entry.slices || []).filter((s) => {
      const tOk = state.track === "composite" || s.track_id === state.track;
      const hOk = state.hz === "combined" || s.horizon === state.hz;
      return tOk && hOk;
    });
  }

  function sliceValue(entry) {
    const matching = matchingSlices(entry);
    if (!matching.length) {
      return {
        index: entry.composite_regime_index,
        ciLow: entry.composite_regime_index,
        ciHigh: entry.composite_regime_index,
        ciHalf: 0,
        bss: entry.mean_bss,
        ece: entry.mean_ece,
        stress: entry.mean_stress_bss,
        trans: entry.mean_transition_bss,
        cf: entry.cf_pass_rate,
      };
    }
    const avg = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
    const lowIndices = matching.map((s) => {
      const denom = Math.max(1e-6, s.brier_report.session_clim_brier);
      return Math.max(0, Math.min(100, 50 + (100 * s.bootstrap_vs_session_clim.ci_low) / denom));
    });
    const highIndices = matching.map((s) => {
      const denom = Math.max(1e-6, s.brier_report.session_clim_brier);
      return Math.max(0, Math.min(100, 50 + (100 * s.bootstrap_vs_session_clim.ci_high) / denom));
    });
    const idx =
      state.track === "composite" && state.hz === "combined"
        ? entry.composite_regime_index
        : avg(matching.map((s) => s.regime_index));
    const ciLow = avg(lowIndices);
    const ciHigh = avg(highIndices);
    const ciHalf = Math.max(0, (ciHigh - ciLow) / 2);
    const cfVals = matching
      .map((s) => (s.counterfactual_audit ? s.counterfactual_audit.pass_rate : null))
      .filter((v) => v !== null);
    return {
      index: idx,
      ciLow,
      ciHigh,
      ciHalf,
      bss:
        state.track === "composite" && state.hz === "combined"
          ? entry.mean_bss
          : avg(matching.map((s) => s.brier_report.bss_vs_session_clim)),
      ece:
        state.track === "composite" && state.hz === "combined"
          ? entry.mean_ece
          : avg(matching.map((s) => s.ece_top1.ece)),
      stress: avg(matching.map((s) => s.brier_report.stress_murphy.bss_vs_base)),
      trans: avg(
        matching.map((s) =>
          s.brier_report.transition_murphy ? s.brier_report.transition_murphy.bss_vs_base : 0
        )
      ),
      cf: cfVals.length ? avg(cfVals) : null,
    };
  }

  function meanEconDD(entry) {
    const vals = Object.entries(entry.economic_utility || {})
      .filter(([k]) => {
        const [tr, hz] = k.split(":");
        return (
          (state.track === "composite" || tr === state.track) &&
          (state.hz === "combined" || hz === state.hz)
        );
      })
      .map(([, v]) => v.drawdown_reduction_pct);
    return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
  }

  function cohScore(entry) {
    if (state.mode === "micro" && entry.micro_metrics) {
      const mVals = Object.entries(entry.micro_metrics)
        .filter(([k]) => {
          const [tr, hz] = k.split(":");
          return (
            (state.track === "composite" || tr === state.track) &&
            (state.hz === "combined" || hz === state.hz)
          );
        })
        .map(([, v]) => v.micro_readiness_score);
      if (mVals.length) {
        return mVals.reduce((a, b) => a + b, 0) / mVals.length;
      }
    }
    const key = state.track === "composite" ? "overall" : state.track;
    const c = (entry.horizon_coherence || {})[key];
    return c ? c.coherence_score : null;
  }

  function latencyValue(entry) {
    if (state.mode === "micro") {
      return entry.pareto.p95_latency_ms;
    }
    return entry.pareto.p50_latency_ms;
  }

  function renderStrategyDirectiveCard(data) {
    const el = document.getElementById("strategy-directive-card");
    if (!el) return;
    const profiles = data.horizon_profiles || {};
    const suiteHz = state.mode === "micro" ? ["5m", "30m", "1h"] : ["4h", "24h"];
    const selectedHz = state.hz === "combined" ? suiteHz : [state.hz];
    const activeProfiles = selectedHz.map((h) => profiles[h]).filter(Boolean);
    if (!activeProfiles.length) {
      el.classList.add("hidden");
      return;
    }
    el.classList.remove("hidden");
    if (activeProfiles.length === 1) {
      const p = activeProfiles[0];
      const strats = (p.best_fit_strategies || [])
        .map((s) => `<li>${s}</li>`)
        .join("");
      const dirs = Object.entries(p.state_directives || {})
        .map(
          ([st, act]) =>
            `<div style="padding:6px 9px;border:1px solid var(--border);border-radius:7px;background:var(--bg-card);font-size:12px;"><code>${st}</code><div class="muted" style="margin-top:2px;">${act}</div></div>`
        )
        .join("");
      el.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:10px;margin-bottom:8px;">
          <div>
            <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:var(--accent);">Horizon Scenario &amp; Best-Fit Strategy Directive</div>
            <h3 style="margin:2px 0 4px;"><code>${p.horizon}</code> — ${p.display_name}</h3>
            <div class="muted" style="font-size:12.5px;">${p.scenario_summary}</div>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <span class="stat-chip">SLA p95 &le; ${p.latency_sla_p95_ms} ms</span>
            <span class="stat-chip">${p.bar_interval} bars &times; ${p.sub_bars_per_window}</span>
            <span class="stat-chip">${p.recommended_model_tier}</span>
          </div>
        </div>
        <div style="font-size:12.5px;margin-bottom:8px;">
          <strong>Best-Fit Strategies:</strong>
          <ul style="margin:4px 0 0 18px;padding:0;">${strats}</ul>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px;">${dirs}</div>`;
      return;
    }
    const cols = activeProfiles
      .map(
        (p) => `
        <div style="padding:10px 12px;border:1px solid var(--border);border-radius:8px;background:var(--bg-card);">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
            <strong><code>${p.horizon}</code> ${p.display_name}</strong>
            <span class="mono muted" style="font-size:11px;">SLA &le; ${p.latency_sla_p95_ms}ms</span>
          </div>
          <div class="muted" style="font-size:12px;margin-bottom:6px;">${p.recommended_model_tier}</div>
          <ul style="margin:0 0 0 16px;padding:0;font-size:12px;">
            ${(p.best_fit_strategies || []).map((s) => `<li>${s}</li>`).join("")}
          </ul>
        </div>`
      )
      .join("");
    el.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <div>
          <strong style="font-size:13.5px;">Best-Fit Strategy Directives by Horizon</strong>
          <span class="muted" style="font-size:12px;margin-left:8px;">Select a single horizon tab above to inspect per-state execution rules.</span>
        </div>
        <a href="use-cases.html" style="font-size:12px;font-weight:600;">Two-Speed Architecture &amp; Full Matrix &rarr;</a>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:10px;">${cols}</div>`;
  }

  function renderHeroAndSuites(data) {
    const entries = data.entries || [];
    const ds = data.dataset || {};
    const counts = ds.counts || {};

    const kv = document.getElementById("kpi-verified");
    const kc = document.getElementById("kpi-corpus");
    const kcs = document.getElementById("kpi-corpus-sub");
    const ki = document.getElementById("kpi-top-index");
    const kis = document.getElementById("kpi-top-index-sub");
    const kcf = document.getElementById("kpi-top-cf");
    const kcfs = document.getElementById("kpi-top-cf-sub");

    if (kv) kv.textContent = `${entries.length}`;
    if (kc) kc.textContent = `${counts.test_windows || 960} + ${counts.counterfactual_cases || 100}`;
    if (kcs) kcs.textContent = `${ds.dataset_version || "replay-v1"} · SHA ${(ds.dataset_sha256 || "").slice(0, 8)}`;

    if (entries.length) {
      const topIdx = [...entries].sort((a, b) => b.composite_regime_index - a.composite_regime_index)[0];
      if (ki) ki.textContent = topIdx.composite_regime_index.toFixed(2);
      if (kis) kis.textContent = topIdx.metadata.name;

      const withCf = entries.filter((e) => e.cf_pass_rate !== null);
      if (withCf.length) {
        const topCf = [...withCf].sort((a, b) => b.cf_pass_rate - a.cf_pass_rate)[0];
        if (kcf) kcf.textContent = `${(topCf.cf_pass_rate * 100).toFixed(1)}%`;
        if (kcfs) kcfs.textContent = topCf.metadata.name;
      }
    }

    const suiteHost = document.getElementById("suite-cards");
    if (!suiteHost) return;
    const topBy = (fn, fmt) =>
      [...entries]
        .sort((a, b) => fn(b) - fn(a))
        .slice(0, 3)
        .map(
          (e, i) => `
          <div class="suite-mini-row">
            <span class="suite-mini-name">${i + 1}. ${e.metadata.name}</span>
            <span class="suite-mini-val">${fmt(fn(e))}</span>
          </div>`
        )
        .join("");

    const suites = [
      {
        id: "composite",
        title: state.mode === "micro" ? "Composite Replay-Micro-v1" : "Composite Replay-v1",
        tag: `${entries.length} Systems`,
        active: state.track === "composite" && state.sortKey === "index",
        rows: topBy((e) => e.composite_regime_index, (v) => v.toFixed(2)),
      },
      {
        id: "crypto-24x7",
        title: "Crypto 24/7 Track",
        tag: "BTC · ETH · SOL",
        active: state.track === "crypto-24x7",
        rows: topBy((e) => e.track_indices["crypto-24x7"] || 0, (v) => v.toFixed(2)),
      },
      {
        id: "tokenized-stocks",
        title: "Tokenized US Stocks",
        tag: "HIP-3 Equities",
        active: state.track === "tokenized-stocks",
        rows: topBy((e) => e.track_indices["tokenized-stocks"] || 0, (v) => v.toFixed(2)),
      },
      {
        id: "cf",
        title: "Causal CF Stress",
        tag: `${counts.counterfactual_cases || 100} Probes`,
        active: state.sortKey === "cf",
        rows: topBy((e) => (e.cf_pass_rate || 0) * 100, (v) => `${v.toFixed(1)}%`),
      },
    ];

    suiteHost.innerHTML = suites
      .map(
        (s) => `
        <button type="button" class="suite-card ${s.active ? "active" : ""}" data-suite="${s.id}">
          <div class="suite-top">
            <span class="suite-title">${s.title}</span>
            <span class="suite-tag">${s.tag}</span>
          </div>
          <div class="suite-mini-list">${s.rows}</div>
        </button>`
      )
      .join("");

    suiteHost.querySelectorAll(".suite-card").forEach((card) => {
      card.addEventListener("click", () => {
        const sid = card.getAttribute("data-suite");
        if (state.mode === "live") {
          state.mode = "replay";
          state.data = state.replayData;
          state.hz = "combined";
          syncHorizonTabs();
          document
            .querySelectorAll("#mode-tabs .filter-btn")
            .forEach((b) => b.classList.toggle("active", b.dataset.mode === "replay"));
        }
        if (sid === "cf") {
          state.track = "composite";
          state.sortKey = "cf";
          state.sortAsc = false;
        } else {
          state.track = sid;
          state.sortKey = "index";
          state.sortAsc = false;
        }
        document
          .querySelectorAll("#track-tabs .filter-btn")
          .forEach((b) => b.classList.toggle("active", b.dataset.track === state.track));
        render();
      });
    });
  }

  function renderPrimaryViz(filtered, selectedEntry) {
    const body = document.getElementById("primary-viz-body");
    const titleEl = document.getElementById("viz-title");
    const subEl = document.getElementById("viz-subtitle");
    if (!body) return;

    if (!filtered.length) {
      body.innerHTML = `<div class="muted" style="padding:14px 0;">No systems match current filters.</div>`;
      return;
    }

    if (state.chartTab === "bars") {
      titleEl.textContent = "Regime Index & 95% Block-Bootstrap CI";
      subEl.textContent = "Dashed line at 50.00 marks Expanding Session Climatology.";
      const minScale = 40;
      const maxScale = 64;
      const pct = (val) => Math.max(0, Math.min(100, ((val - minScale) / (maxScale - minScale)) * 100));
      const anchorLeft = pct(50).toFixed(2);

      const rowsHtml = filtered
        .map((e, i) => {
          const sv = sliceValue(e);
          const color = METHOD_COLORS[e.metadata.method_type] || "#0284c7";
          const isSel = selectedEntry && selectedEntry.metadata.submission_id === e.metadata.submission_id;
          const barW = pct(sv.index).toFixed(2);
          const ciLeft = pct(sv.ciLow).toFixed(2);
          const ciWidth = Math.max(0.5, pct(sv.ciHigh) - pct(sv.ciLow)).toFixed(2);
          return `
            <div class="hbar-row ${isSel ? "selected-row" : ""}" data-id="${e.metadata.submission_id}">
              <div class="hbar-name">
                <span class="mono muted" style="min-width:20px;">${i + 1}.</span>
                <span style="overflow:hidden;text-overflow:ellipsis;">${e.metadata.name}</span>
              </div>
              <div class="hbar-track">
                <div class="hbar-anchor" style="left:${anchorLeft}%;" title="Session Climatology = 50.00"></div>
                <div class="hbar-fill" style="width:${barW}%;background:${color};"></div>
                <div class="hbar-ci" style="left:${ciLeft}%;width:${ciWidth}%;" title="95% CI: [${sv.ciLow.toFixed(2)}, ${sv.ciHigh.toFixed(2)}]"></div>
              </div>
              <div class="hbar-val">
                <span>${sv.index.toFixed(2)}</span>
                <span class="ci-sub">±${sv.ciHalf.toFixed(1)}</span>
              </div>
            </div>`;
        })
        .join("");

      body.innerHTML = `
        <div class="hbar-list">${rowsHtml}</div>
        <div class="viz-legend">
          <span class="legend-item"><span class="legend-dot" style="background:#059669"></span>Non-LLM Algorithm</span>
          <span class="legend-item"><span class="legend-dot" style="background:#64748b"></span>Non-LLM Baseline</span>
          <span class="legend-item"><span class="legend-dot" style="background:#4f46e5"></span>Open Agent Harness</span>
          <span class="legend-item"><span class="legend-dot" style="background:#0284c7"></span>Fair-Prompt LLM</span>
          <span class="legend-item"><span class="legend-dot" style="background:#d97706"></span>Zero-Shot / Distilled</span>
        </div>`;

      body.querySelectorAll(".hbar-row[data-id]").forEach((row) => {
        row.addEventListener("click", () => {
          state.selectedId = row.getAttribute("data-id");
          render();
        });
      });
      return;
    }

    if (state.chartTab === "quadrant") {
      titleEl.textContent = "Calibration Skill vs. Counterfactual Stress Pass Rate";
      subEl.textContent = "Probabilistic skill (Regime Index) against out-of-distribution shock sensitivity (RegimeBench-CF %).";
      const w = 780, h = 285, padL = 54, padR = 26, padT = 22, padB = 40;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;
      const scores = filtered.map((e) => sliceValue(e).index);
      const minY = Math.min(44, ...scores) - 1.5;
      const maxY = Math.max(58, ...scores) + 1.5;
      const mapX = (cf) => padL + (Math.max(0, Math.min(100, cf)) / 100) * plotW;
      const mapY = (idx) => padT + plotH - ((idx - minY) / Math.max(1, maxY - minY)) * plotH;

      const points = filtered
        .map((e) => {
          const sv = sliceValue(e);
          const cfPct = (sv.cf !== null ? sv.cf : 0) * 100;
          const x = mapX(cfPct);
          const y = mapY(sv.index);
          const color = METHOD_COLORS[e.metadata.method_type] || "#0284c7";
          const isSel = selectedEntry && selectedEntry.metadata.submission_id === e.metadata.submission_id;
          const lblX = cfPct > 72 ? x - 10 : x + 10;
          const anchor = cfPct > 72 ? "end" : "start";
          return `
            <g class="scatter-pt" data-id="${e.metadata.submission_id}" style="cursor:pointer;">
              <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isSel ? 8.5 : 6.5}" fill="${color}" stroke="var(--text)" stroke-width="${isSel ? 2.2 : 1}">
                <title>${e.metadata.name}: Index ${sv.index.toFixed(2)}, CF ${cfPct.toFixed(1)}%</title>
              </circle>
              <text x="${lblX.toFixed(1)}" y="${(y + 4).toFixed(1)}" fill="var(--text)" font-size="11" font-weight="${isSel ? 700 : 500}" text-anchor="${anchor}">${e.metadata.name.replace(" (Fair-Prompt)", "").replace(" (HistGBM)", "").replace(" (2-Stage Reference)", "")}</text>
            </g>`;
        })
        .join("");

      body.innerHTML = `
        <svg viewBox="0 0 ${w} ${h}" width="100%" style="max-height:295px;">
          <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="var(--border-strong)" rx="4" />
          <line x1="${padL}" y1="${mapY(50).toFixed(1)}" x2="${w - padR}" y2="${mapY(50).toFixed(1)}" stroke="var(--subtle)" stroke-dasharray="4 4" />
          <line x1="${mapX(50).toFixed(1)}" y1="${padT}" x2="${mapX(50).toFixed(1)}" y2="${h - padB}" stroke="var(--subtle)" stroke-dasharray="4 4" />
          <text x="${w - padR - 8}" y="${padT + 16}" fill="var(--good)" font-size="11" font-weight="600" text-anchor="end">Skillful &amp; Stress-Robust</text>
          <text x="${padL + 8}" y="${padT + 16}" fill="var(--warn)" font-size="11" text-anchor="start">Strong Brier, Fragile Under Shock</text>
          <text x="${padL + plotW / 2}" y="${h - 10}" fill="var(--muted)" font-size="11.5" text-anchor="middle">RegimeBench-CF Pass Rate (%)</text>
          <text x="16" y="${padT + plotH / 2}" fill="var(--muted)" font-size="11.5" text-anchor="middle" transform="rotate(-90 16 ${padT + plotH / 2})">Regime Index</text>
          ${points}
        </svg>`;

      body.querySelectorAll(".scatter-pt[data-id]").forEach((g) => {
        g.addEventListener("click", () => {
          state.selectedId = g.getAttribute("data-id");
          render();
        });
      });
      return;
    }

    titleEl.textContent = "Skill vs. Inference Cost ($ / 1k Windows) Pareto Frontier";
    subEl.textContent = "Dashed line links Pareto-optimal (★) systems across division cost/skill tradeoffs.";
    const w = 780, h = 285, padL = 54, padR = 30, padT = 22, padB = 40;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const scores = filtered.map((e) => sliceValue(e).index);
    const minY = Math.min(44, ...scores) - 1.5;
    const maxY = Math.max(58, ...scores) + 1.5;
    const maxCost = Math.max(5.0, ...filtered.map((e) => e.pareto.cost_per_1k_usd)) * 1.1;
    const mapX = (cost) => padL + (cost / maxCost) * plotW;
    const mapY = (idx) => padT + plotH - ((idx - minY) / Math.max(1, maxY - minY)) * plotH;

    const paretoPts = [...filtered]
      .filter((e) => e.is_pareto_optimal)
      .sort((a, b) => a.pareto.cost_per_1k_usd - b.pareto.cost_per_1k_usd || sliceValue(b).index - sliceValue(a).index);
    const poly =
      paretoPts.length >= 2
        ? `<polyline points="${paretoPts.map((e) => `${mapX(e.pareto.cost_per_1k_usd).toFixed(1)},${mapY(sliceValue(e).index).toFixed(1)}`).join(" ")}" fill="none" stroke="var(--warn)" stroke-width="1.6" stroke-dasharray="4 4" />`
        : "";

    const dots = filtered
      .map((e) => {
        const sv = sliceValue(e);
        const cost = e.pareto.cost_per_1k_usd;
        const x = mapX(cost);
        const y = mapY(sv.index);
        const color = METHOD_COLORS[e.metadata.method_type] || "#0284c7";
        const isSel = selectedEntry && selectedEntry.metadata.submission_id === e.metadata.submission_id;
        const anchor = cost > maxCost * 0.72 ? "end" : "start";
        const lblX = cost > maxCost * 0.72 ? x - 10 : x + 10;
        return `
          <g class="scatter-pt" data-id="${e.metadata.submission_id}" style="cursor:pointer;">
            <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isSel ? 8.5 : 6.5}" fill="${color}" stroke="${e.is_pareto_optimal ? "var(--warn)" : "var(--text)"}" stroke-width="${e.is_pareto_optimal ? 2.4 : 1}">
              <title>${e.metadata.name}: Index ${sv.index.toFixed(2)}, $${cost.toFixed(2)}/1k, p50 ${e.pareto.p50_latency_ms.toFixed(0)}ms</title>
            </circle>
            <text x="${lblX.toFixed(1)}" y="${(y + 4).toFixed(1)}" fill="var(--text)" font-size="11" text-anchor="${anchor}">${e.metadata.name.replace(" (Fair-Prompt)", "")}</text>
          </g>`;
      })
      .join("");

    body.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" style="max-height:295px;">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="var(--border-strong)" rx="4" />
        <line x1="${padL}" y1="${mapY(50).toFixed(1)}" x2="${w - padR}" y2="${mapY(50).toFixed(1)}" stroke="var(--subtle)" stroke-dasharray="4 4" />
        ${poly}
        ${dots}
        <text x="${padL + plotW / 2}" y="${h - 10}" fill="var(--muted)" font-size="11.5" text-anchor="middle">Inference Cost ($ USD / 1,000 Windows)</text>
        <text x="16" y="${padT + plotH / 2}" fill="var(--muted)" font-size="11.5" text-anchor="middle" transform="rotate(-90 16 ${padT + plotH / 2})">Regime Index</text>
      </svg>`;

    body.querySelectorAll(".scatter-pt[data-id]").forEach((g) => {
      g.addEventListener("click", () => {
        state.selectedId = g.getAttribute("data-id");
        render();
      });
    });
  }

  function renderRadar(entry, compareEntry) {
    const container = document.getElementById("radar-container");
    const title = document.getElementById("radar-title");
    if (!container || !entry) return;
    title.textContent = compareEntry
      ? `5-Axis Profile: ${entry.metadata.name} vs. Peer`
      : `5-Axis Profile — ${entry.metadata.name}`;

    const axisValues = (ent) => {
      const slices = matchingSlices(ent);
      const useSlices = slices.length ? slices : ent.slices || [];
      const avgAxis = (k) =>
        useSlices.reduce((acc, s) => acc + s.axes[k], 0) / Math.max(1, useSlices.length);
      return [
        { label: "Skill", val: avgAxis("skill") },
        { label: "Calibration", val: avgAxis("calibration") },
        { label: "Stress/Trans", val: avgAxis("stress_transition") },
        { label: "Causal CF", val: avgAxis("causal_robustness") },
        { label: "Epistemic", val: avgAxis("epistemic_honesty") },
      ];
    };

    const primaryAxes = axisValues(entry);
    const compareAxes = compareEntry ? axisValues(compareEntry) : null;
    const cx = 185, cy = 135, rMax = 88;
    const n = primaryAxes.length;

    const rings = [25, 50, 75, 100]
      .map((pct) => {
        const r = (pct / 100) * rMax;
        const pts = primaryAxes
          .map((_, i) => {
            const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
            return `${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`;
          })
          .join(" ");
        return `<polygon points="${pts}" fill="none" stroke="var(--border-strong)" stroke-width="1" />`;
      })
      .join("");

    const spokes = primaryAxes
      .map((ax, i) => {
        const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
        const x2 = cx + rMax * Math.cos(a);
        const y2 = cy + rMax * Math.sin(a);
        const lx = cx + (rMax + 24) * Math.cos(a);
        const ly = cy + (rMax + 16) * Math.sin(a);
        return `
          <line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="var(--border-strong)" stroke-width="1" />
          <text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" fill="var(--text-soft)" font-size="11" text-anchor="middle">${ax.label} (${ax.val.toFixed(0)})</text>`;
      })
      .join("");

    const toPoly = (axesList) =>
      axesList
        .map((ax, i) => {
          const r = (Math.max(0, Math.min(100, ax.val)) / 100) * rMax;
          const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
          return `${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`;
        })
        .join(" ");

    const cmpPoly = compareAxes
      ? `<polygon points="${toPoly(compareAxes)}" fill="rgba(79,70,229,0.14)" stroke="var(--accent-2)" stroke-width="2" stroke-dasharray="4 3" />`
      : "";

    container.innerHTML = `
      <svg viewBox="0 0 370 265" width="100%" style="max-height:245px;">
        ${rings}
        ${spokes}
        ${cmpPoly}
        <polygon points="${toPoly(primaryAxes)}" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="2.2" />
      </svg>
      <div class="viz-legend" style="margin-top:6px;padding-top:6px;">
        <span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>${entry.metadata.name}</span>
        ${compareEntry ? `<span class="legend-item"><span class="legend-dot" style="background:var(--accent-2)"></span>${compareEntry.metadata.name}</span>` : ""}
      </div>`;
  }

  function reliabilityCurvePoints(entry) {
    const slices = matchingSlices(entry);
    const useSlices = slices.length ? slices : entry.slices || [];
    const byBin = Array.from({ length: 10 }, () => ({ cnt: 0, predSum: 0, hitSum: 0 }));
    for (const s of useSlices) {
      for (const b of (s.ece_top1 && s.ece_top1.bins) || []) {
        if (!b.count) continue;
        const idx = Math.max(0, Math.min(9, b.bin_index));
        byBin[idx].cnt += b.count;
        byBin[idx].predSum += b.mean_pred * b.count;
        byBin[idx].hitSum += b.empirical_rate * b.count;
      }
    }
    return byBin
      .filter((b) => b.cnt >= 3)
      .map((b) => ({
        x: b.predSum / b.cnt,
        y: b.hitSum / b.cnt,
        cnt: b.cnt,
      }));
  }

  function renderReliability(entry, compareEntry) {
    const container = document.getElementById("reliability-container");
    if (!container || !entry) return;
    const w = 390, h = 235, padL = 44, padR = 16, padT = 16, padB = 36;
    const pw = w - padL - padR, ph = h - padT - padB;
    const mapX = (v) => padL + v * pw;
    const mapY = (v) => padT + ph - v * ph;

    const ptsA = reliabilityCurvePoints(entry);
    const ptsB = compareEntry ? reliabilityCurvePoints(compareEntry) : [];

    const drawSeries = (pts, stroke, dashed) => {
      if (!pts.length) return "";
      const poly =
        pts.length >= 2
          ? `<polyline points="${pts.map((p) => `${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`).join(" ")}" fill="none" stroke="${stroke}" stroke-width="2" ${dashed ? 'stroke-dasharray="4 3"' : ""} />`
          : "";
      const circles = pts
        .map(
          (p) =>
            `<circle cx="${mapX(p.x).toFixed(1)}" cy="${mapY(p.y).toFixed(1)}" r="${Math.min(7, 3 + Math.sqrt(p.cnt) * 0.22).toFixed(1)}" fill="${stroke}" opacity="0.92"><title>Pred ${(p.x * 100).toFixed(1)}% vs Hit ${(p.y * 100).toFixed(1)}% (n=${p.cnt})</title></circle>`
        )
        .join("");
      return poly + circles;
    };

    const grid = [0.2, 0.4, 0.6, 0.8]
      .map(
        (v) => `
        <line x1="${padL}" y1="${mapY(v).toFixed(1)}" x2="${w - padR}" y2="${mapY(v).toFixed(1)}" stroke="var(--border)" />
        <line x1="${mapX(v).toFixed(1)}" y1="${padT}" x2="${mapX(v).toFixed(1)}" y2="${h - padB}" stroke="var(--border)" />
        <text x="${padL - 6}" y="${(mapY(v) + 3).toFixed(1)}" fill="var(--subtle)" font-size="10" text-anchor="end">${v.toFixed(1)}</text>
        <text x="${mapX(v).toFixed(1)}" y="${h - padB + 14}" fill="var(--subtle)" font-size="10" text-anchor="middle">${v.toFixed(1)}</text>`
      )
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" style="max-height:245px;">
        <rect x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="none" stroke="var(--border-strong)" />
        ${grid}
        <line x1="${mapX(0)}" y1="${mapY(0)}" x2="${mapX(1)}" y2="${mapY(1)}" stroke="var(--subtle)" stroke-dasharray="4 4" />
        ${drawSeries(ptsB, "var(--accent-2)", true)}
        ${drawSeries(ptsA, "var(--accent)", false)}
        <text x="${padL + pw / 2}" y="${h - 6}" fill="var(--muted)" font-size="10.5" text-anchor="middle">Predicted Top-1 Probability</text>
        <text x="13" y="${padT + ph / 2}" fill="var(--muted)" font-size="10.5" text-anchor="middle" transform="rotate(-90 13 ${padT + ph / 2})">Realized Frequency</text>
      </svg>
      <div class="viz-legend" style="margin-top:6px;padding-top:6px;">
        <span class="legend-item">ECE ↓: <strong>${entry.mean_ece.toFixed(4)}</strong></span>
        ${compareEntry ? `<span class="legend-item">Peer ECE: <strong>${compareEntry.mean_ece.toFixed(4)}</strong></span>` : ""}
      </div>`;
  }

  function renderDetails(entry) {
    const el = document.getElementById("detail-content");
    const titleEl = document.getElementById("drawer-title");
    if (!el || !entry) return;
    const m = entry.metadata;
    if (titleEl) {
      titleEl.innerHTML = `${m.name} <span class="badge mt-${m.method_type}" style="margin-left:8px;">${m.method_label}</span>`;
    }

    const dd = meanEconDD(entry);
    const coh = cohScore(entry);
    const sv = sliceValue(entry);

    const slicesRows = (entry.slices || [])
      .map((s) => {
        const ci = s.bootstrap_vs_session_clim;
        const denom = Math.max(1e-6, s.brier_report.session_clim_brier);
        const idxLow = 50 + (100 * ci.ci_low) / denom;
        const idxHigh = 50 + (100 * ci.ci_high) / denom;
        const ec = entry.economic_utility[`${s.track_id}:${s.horizon}`];
        const cf = s.counterfactual_audit ? `${(s.counterfactual_audit.pass_rate * 100).toFixed(1)}%` : "—";
        const tieredTip =
          ec && ec.session_tiered_drawdown_reduction_pct !== null && ec.session_tiered_drawdown_reduction_pct !== undefined
            ? ` title="Session-tiered spread sensitivity (6/10/18 bps HIP-3): DD ${ec.session_tiered_drawdown_reduction_pct >= 0 ? "+" : ""}${ec.session_tiered_drawdown_reduction_pct.toFixed(1)}%, avg fee ${(ec.avg_effective_fee_bps || ec.fee_bps).toFixed(1)} bps"`
            : "";
        return `
          <tr>
            <td><code>${s.track_id}</code></td>
            <td><code>${s.horizon}</code></td>
            <td class="num"><strong>${s.regime_index.toFixed(2)}</strong></td>
            <td class="num">${s.brier_report.multiclass_brier.toFixed(4)}</td>
            <td class="num ${s.brier_report.bss_vs_session_clim >= 0 ? "good" : "bad"}">${s.brier_report.bss_vs_session_clim >= 0 ? "+" : ""}${s.brier_report.bss_vs_session_clim.toFixed(4)}</td>
            <td class="num">[${idxLow.toFixed(2)}, ${idxHigh.toFixed(2)}] (p=${ci.p_value.toFixed(3)})</td>
            <td class="num">${s.ece_top1.ece.toFixed(4)}</td>
            <td class="num ${s.brier_report.stress_murphy.bss_vs_base >= 0 ? "good" : "bad"}">${s.brier_report.stress_murphy.bss_vs_base >= 0 ? "+" : ""}${s.brier_report.stress_murphy.bss_vs_base.toFixed(4)}</td>
            <td class="num">${cf}</td>
            <td class="num"${tieredTip}>${ec ? (ec.drawdown_reduction_pct >= 0 ? "+" : "") + ec.drawdown_reduction_pct.toFixed(1) + "%" : "—"}</td>
            <td class="num">${ec ? ec.tail_loss_avoidance_pct.toFixed(1) + "%" : "—"}</td>
          </tr>`;
      })
      .join("");

    const microBlock =
      entry.micro_metrics && Object.keys(entry.micro_metrics).length
        ? `
      <h4 style="margin:14px 0 8px;font-size:13.5px;">RegimeBench-Micro Execution &amp; Safety Diagnostics</h4>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Track</th><th>Horizon</th><th class="num">p95 ms</th><th class="num">SLA</th>
              <th class="num">SLA Pass</th><th class="num">Stress Recall</th><th class="num">False Alarm</th>
              <th class="num">Churn Ratio</th><th class="num">Quote Prot (bps)</th><th class="num">Micro Ready</th>
            </tr>
          </thead>
          <tbody>
            ${Object.values(entry.micro_metrics)
              .map(
                (mm) => `
              <tr>
                <td><code>${mm.track_id}</code></td>
                <td><code>${mm.horizon}</code></td>
                <td class="num">${mm.p95_latency_ms.toFixed(2)}</td>
                <td class="num">&le;${mm.latency_sla_ms.toFixed(0)}ms ${mm.meets_latency_sla ? '<span class="good">OK</span>' : '<span class="bad">MISS</span>'}</td>
                <td class="num">${(mm.latency_sla_pass_rate * 100).toFixed(1)}%</td>
                <td class="num">${(mm.stress_early_warning_recall * 100).toFixed(1)}%</td>
                <td class="num">${(mm.stress_false_alarm_rate * 100).toFixed(1)}%</td>
                <td class="num">${mm.churn_ratio.toFixed(2)}x</td>
                <td class="num ${mm.quote_protection_bps >= 0 ? "good" : "bad"}">${mm.quote_protection_bps >= 0 ? "+" : ""}${mm.quote_protection_bps.toFixed(1)}</td>
                <td class="num"><strong>${mm.micro_readiness_score.toFixed(1)}</strong></td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>`
        : "";

    el.innerHTML = `
      <div class="slice-metrics-grid">
        <div class="mini-stat">
          <div class="mini-stat-label">Active View Index</div>
          <div class="mini-stat-val">${sv.index.toFixed(2)} <span class="ci-sub">±${sv.ciHalf.toFixed(2)}</span></div>
        </div>
        <div class="mini-stat">
          <div class="mini-stat-label">Uncertainty Spearman</div>
          <div class="mini-stat-val">${entry.uncertainty_spearman !== null ? (entry.uncertainty_spearman >= 0 ? "+" : "") + entry.uncertainty_spearman.toFixed(4) : "—"}</div>
        </div>
        <div class="mini-stat">
          <div class="mini-stat-label">Econ DD Reduction</div>
          <div class="mini-stat-val">${dd >= 0 ? "+" : ""}${dd.toFixed(1)}%</div>
        </div>
        <div class="mini-stat">
          <div class="mini-stat-label">${state.mode === "micro" ? "Micro Ready / Gate A" : "Coherence / Gate A"}</div>
          <div class="mini-stat-val">${coh !== null ? coh.toFixed(1) : "—"} · ${(entry.gate_a_pass_rate * 100).toFixed(0)}%</div>
        </div>
      </div>

      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:10px;font-size:12px;" class="muted">
        <div>
          <code>${m.submission_id}</code> · <code>${m.provider}/${m.model_id}</code> · ${m.verification_status} · ${m.authors.join(", ")}
        </div>
        <div class="mono">SHA-256: ${m.dataset_sha256.slice(0, 16)}...</div>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Track</th><th>Horizon</th><th class="num">Index</th><th class="num">Brier ↓</th>
              <th class="num">BSS</th><th class="num">95% Index CI (p-val)</th><th class="num">ECE ↓</th>
              <th class="num">Stress BSS</th><th class="num">CF Pass</th><th class="num">Econ DD Red</th>
              <th class="num">Tail Avoid</th>
            </tr>
          </thead>
          <tbody>${slicesRows}</tbody>
        </table>
      </div>
      ${microBlock}`;
  }

  function render() {
    if (!state.data) return;
    renderHeroAndSuites(state.data);

    const replayPanel = document.getElementById("replay-panel");
    const livePanel = document.getElementById("live-panel");
    if (state.mode === "live") {
      replayPanel.classList.add("hidden");
      livePanel.classList.remove("hidden");
      renderLive(state.data.live || {});
      return;
    }
    replayPanel.classList.remove("hidden");
    livePanel.classList.add("hidden");
    renderStrategyDirectiveCard(state.data);

    const cohHeader = document.getElementById("coh-col-header");
    const latHeader = document.getElementById("lat-col-header");
    if (cohHeader) cohHeader.textContent = state.mode === "micro" ? "Ready" : "Coh";
    if (latHeader) latHeader.textContent = state.mode === "micro" ? "p95 ms" : "p50 ms";

    const q = state.search.trim().toLowerCase();
    const filtered = (state.data.entries || []).filter((e) => {
      if (state.cat !== "all" && e.metadata.category !== state.cat) return false;
      if (state.mt !== "all" && e.metadata.method_type !== state.mt) return false;
      if (q) {
        const hay = `${e.metadata.name} ${e.metadata.submission_id} ${e.metadata.provider} ${e.metadata.model_id} ${e.metadata.method_label}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const dir = state.sortAsc ? 1 : -1;
    filtered.sort((a, b) => {
      const va = sliceValue(a), vb = sliceValue(b);
      if (state.sortKey === "ece") return (va.ece - vb.ece) * (state.sortAsc ? -1 : 1);
      if (state.sortKey === "cost") return (a.pareto.cost_per_1k_usd - b.pareto.cost_per_1k_usd) * (state.sortAsc ? -1 : 1);
      if (state.sortKey === "lat") return (latencyValue(a) - latencyValue(b)) * (state.sortAsc ? -1 : 1);
      if (state.sortKey === "floor") return (b.worst_track_index - a.worst_track_index) * -dir;
      if (state.sortKey === "crypto") return ((b.track_indices["crypto-24x7"] || 0) - (a.track_indices["crypto-24x7"] || 0)) * -dir;
      if (state.sortKey === "stocks") return ((b.track_indices["tokenized-stocks"] || 0) - (a.track_indices["tokenized-stocks"] || 0)) * -dir;
      if (state.sortKey === "bss") return (vb.bss - va.bss) * -dir;
      if (state.sortKey === "cf") return ((vb.cf || 0) - (va.cf || 0)) * -dir;
      if (state.sortKey === "econ") return (meanEconDD(b) - meanEconDD(a)) * -dir;
      if (state.sortKey === "coh") return ((cohScore(b) || 0) - (cohScore(a) || 0)) * -dir;
      return (vb.index - va.index) * -dir;
    });

    if (!state.selectedId && filtered.length) {
      state.selectedId = filtered[0].metadata.submission_id;
    }
    const selectedEntry =
      filtered.find((e) => e.metadata.submission_id === state.selectedId) || filtered[0];

    const allEntries = state.data.entries || [];
    const compareSelect = document.getElementById("compare-select");
    if (compareSelect && selectedEntry) {
      if (!state.compareId || state.compareId === selectedEntry.metadata.submission_id) {
        const peer = allEntries.find((e) => e.metadata.submission_id !== selectedEntry.metadata.submission_id);
        state.compareId = peer ? peer.metadata.submission_id : "";
      }
      compareSelect.innerHTML =
        `<option value="">— None —</option>` +
        allEntries
          .filter((e) => e.metadata.submission_id !== selectedEntry.metadata.submission_id)
          .map(
            (e) =>
              `<option value="${e.metadata.submission_id}" ${e.metadata.submission_id === state.compareId ? "selected" : ""}>${e.metadata.name} (${e.composite_regime_index.toFixed(2)})</option>`
          )
          .join("");
    }
    const compareEntry =
      allEntries.find((e) => e.metadata.submission_id === state.compareId) || null;

    document.querySelectorAll("th[data-sort]").forEach((th) => {
      th.classList.toggle("sorted-active", th.dataset.sort === state.sortKey);
    });

    const tbody = document.getElementById("leaderboard-body");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="15" class="muted">No matching submissions.</td></tr>`;
    } else {
      tbody.innerHTML = filtered
        .map((e, i) => {
          const sv = sliceValue(e);
          const m = e.metadata;
          const dd = meanEconDD(e);
          const coh = cohScore(e);
          const isSel = selectedEntry && m.submission_id === selectedEntry.metadata.submission_id;
          const rankCls = i < 3 ? `rank-${i + 1}` : "";
          const isFrontierNew = m.provider.includes("cli") || m.method_type === "zero_shot_model";
          const fillColor = METHOD_COLORS[m.method_type] || "#0284c7";
          const barPct = Math.max(4, Math.min(100, ((sv.index - 40) / 24) * 100)).toFixed(1);
          return `
            <tr class="${isSel ? "selected-row" : ""}" data-id="${m.submission_id}">
              <td><span class="rank-badge ${rankCls}">${i + 1}</span></td>
              <td>
                <div class="sys-cell">
                  <div class="sys-name-row">
                    <span>${m.name}</span>
                    ${e.is_pareto_optimal ? '<span title="Pareto Optimal" style="color:var(--warn);">★</span>' : ""}
                    ${isFrontierNew ? '<span class="new-pill">NEW</span>' : ""}
                  </div>
                  <div class="sys-sub">${m.provider} · ${m.model_id}</div>
                </div>
              </td>
              <td><span class="badge mt-${m.method_type}">${m.method_label}</span></td>
              <td>${m.category === "agent_harness" ? "Agent / Harness" : "Models & ML"}</td>
              <td class="num">
                <div class="micro-score">
                  <span><strong>${sv.index.toFixed(2)}</strong><span class="ci-sub">±${sv.ciHalf.toFixed(1)}</span></span>
                  <div class="micro-bar-wrap"><div class="micro-bar-fill" style="width:${barPct}%;background:${fillColor};"></div></div>
                </div>
              </td>
              <td class="num">${e.worst_track_index.toFixed(2)}</td>
              <td class="num">${(e.track_indices["crypto-24x7"] || 0).toFixed(2)}</td>
              <td class="num">${(e.track_indices["tokenized-stocks"] || 0).toFixed(2)}</td>
              <td class="num ${sv.bss >= 0 ? "good" : "bad"}">${sv.bss >= 0 ? "+" : ""}${sv.bss.toFixed(4)}</td>
              <td class="num">${sv.ece.toFixed(4)}</td>
              <td class="num">${sv.cf !== null ? (sv.cf * 100).toFixed(1) + "%" : "—"}</td>
              <td class="num">${dd >= 0 ? "+" : ""}${dd.toFixed(1)}%</td>
              <td class="num">${coh !== null ? coh.toFixed(1) : "—"}</td>
              <td class="num">$${e.pareto.cost_per_1k_usd.toFixed(2)}</td>
              <td class="num">${latencyValue(e).toFixed(2)}</td>
            </tr>`;
        })
        .join("");

      tbody.querySelectorAll("tr[data-id]").forEach((tr) => {
        tr.addEventListener("click", () => {
          state.selectedId = tr.getAttribute("data-id");
          render();
        });
      });
    }

    renderPrimaryViz(filtered, selectedEntry);
    if (selectedEntry) {
      renderRadar(selectedEntry, compareEntry);
      renderReliability(selectedEntry, compareEntry);
      renderDetails(selectedEntry);
    }
  }

  function renderLive(live) {
    const el = document.getElementById("live-content");
    if (!el) return;
    const pkts = live.latest_packets || [];
    const entries = live.entries || [];
    el.innerHTML = `
      <div class="pill-row" style="margin-top:0;margin-bottom:14px;">
        <span class="stat-chip">Status: ${live.status || "initialized"}</span>
        <span class="stat-chip">Live Packets: ${live.n_live_packets || 0}</span>
        <span class="stat-chip">Settled: ${live.n_settled || 0}</span>
        <span class="stat-chip">Updated: ${live.updated_utc || "—"}</span>
      </div>
      <h3>Recent Commit-Before-Close Packets</h3>
      <div class="table-wrap" style="margin-bottom:16px;">
        <table>
          <thead><tr><th>Track</th><th>Horizon</th><th>As-Of UTC</th><th>Settles After UTC</th><th>Status</th><th>Digest</th></tr></thead>
          <tbody>
            ${pkts.length ? pkts.map((p) => `
              <tr>
                <td><code>${p.track_id}</code></td><td><code>${p.horizon}</code></td><td>${p.as_of_utc}</td><td>${p.settles_after_utc}</td>
                <td>${p.settled ? '<span class="good">Settled</span>' : '<span class="warn">Open</span>'}</td>
                <td class="mono">${p.packet_id.slice(0, 14)}...</td>
              </tr>`).join("") : '<tr><td colspan="6" class="muted">No live packets yet.</td></tr>'}
          </tbody>
        </table>
      </div>
      <h3>Settled Live Scores</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Submission ID</th><th class="num">Valid Commits</th><th class="num">Settled</th><th class="num">Mean Brier ↓</th><th class="num">Approx Index</th></tr></thead>
          <tbody>
            ${entries.length ? entries.map((r) => `
              <tr>
                <td><code>${r.submission_id}</code></td><td class="num">${r.n_valid_commits}</td><td class="num">${r.n_settled}</td>
                <td class="num">${r.mean_brier.toFixed(4)}</td><td class="num">${r.regime_index_approx.toFixed(2)}</td>
              </tr>`).join("") : '<tr><td colspan="5" class="muted">Awaiting first settled live commitments (GitHub Actions runs every 4h).</td></tr>'}
          </tbody>
        </table>
      </div>`;
  }

  function renderHomePosts(postsData) {
    const grid = document.getElementById("home-posts-grid");
    if (!grid) return;
    const published = (postsData.posts || []).filter((p) => p.status === "published").slice(0, 3);
    if (!published.length) {
      grid.innerHTML = `<div class="card muted">No published posts found.</div>`;
      return;
    }
    grid.innerHTML = published
      .map(
        (p) => `
        <a href="${p.href}" class="post-card" style="text-decoration:none;color:inherit;">
          <div>
            <div class="post-meta-row">
              <span class="post-cat">${p.category}</span>
              <span>${p.date}</span>
              <span>· ${p.read_time}</span>
            </div>
            <h3>${p.title}</h3>
            <p class="muted" style="font-size:13px;margin:0 0 10px;">${p.summary}</p>
          </div>
          <div style="font-size:12.5px;font-weight:600;color:var(--accent);">Read →</div>
        </a>`
      )
      .join("");
  }

  function wireControls() {
    document.querySelectorAll("#mode-tabs .filter-btn").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#mode-tabs .filter-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.mode = b.dataset.mode;
        if (state.mode === "micro" && state.microData) {
          state.data = state.microData;
        } else if (state.replayData) {
          state.data = state.replayData;
        }
        state.hz = "combined";
        state.selectedId = null;
        state.compareId = null;
        syncHorizonTabs();
        render();
      })
    );
    document.querySelectorAll("#category-tabs .filter-btn").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#category-tabs .filter-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.cat = b.dataset.cat;
        state.selectedId = null;
        render();
      })
    );
    document.querySelectorAll("#method-tabs .filter-btn").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#method-tabs .filter-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.mt = b.dataset.mt;
        state.selectedId = null;
        render();
      })
    );
    document.querySelectorAll("#track-tabs .filter-btn").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#track-tabs .filter-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.track = b.dataset.track;
        render();
      })
    );
    const horizonTabsHost = document.getElementById("horizon-tabs");
    if (horizonTabsHost) {
      horizonTabsHost.addEventListener("click", (ev) => {
        const b = ev.target && ev.target.closest ? ev.target.closest(".filter-btn") : null;
        if (!b || !b.dataset.hz) return;
        horizonTabsHost.querySelectorAll(".filter-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.hz = b.dataset.hz;
        render();
      });
    }
    document.querySelectorAll("#chart-tabs .chart-tab").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#chart-tabs .chart-tab").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.chartTab = b.dataset.chart;
        render();
      })
    );
    document.querySelectorAll("th[data-sort]").forEach((th) =>
      th.addEventListener("click", () => {
        if (state.sortKey === th.dataset.sort) {
          state.sortAsc = !state.sortAsc;
        } else {
          state.sortKey = th.dataset.sort;
          state.sortAsc = false;
        }
        render();
      })
    );
    const searchInput = document.getElementById("search-input");
    if (searchInput) {
      searchInput.addEventListener("input", () => {
        state.search = searchInput.value;
        render();
      });
    }
    const compareSelect = document.getElementById("compare-select");
    if (compareSelect) {
      compareSelect.addEventListener("change", () => {
        state.compareId = compareSelect.value;
        render();
      });
    }
  }

  wireControls();
  Promise.all([
    fetch("data/leaderboard.json").then((r) => r.json()),
    fetch("data/leaderboard_micro.json")
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null),
  ])
    .then(([replayData, microData]) => {
      state.replayData = replayData;
      state.microData = microData;
      if (state.mode === "micro" && microData) {
        state.data = microData;
        document
          .querySelectorAll("#mode-tabs .filter-btn")
          .forEach((b) => b.classList.toggle("active", b.dataset.mode === "micro"));
      } else {
        state.mode = "replay";
        state.data = replayData;
      }
      syncHorizonTabs();
      render();
    })
    .catch((err) => {
      document.getElementById("leaderboard-body").innerHTML = `<tr><td colspan="15" class="bad">Failed to load leaderboard JSON: ${err}</td></tr>`;
    });

  fetch("data/posts.json")
    .then((r) => r.json())
    .then((postsData) => renderHomePosts(postsData))
    .catch(() => {});
})();
