(function initLeaderboard() {
  const state = {
    data: null,
    mode: "replay",
    cat: "all",
    mt: "all",
    track: "composite",
    hz: "combined",
    selectedId: null,
    sortKey: "index",
  };

  function sliceValue(entry) {
    if (state.track === "composite" && state.hz === "combined") {
      return {
        index: entry.composite_regime_index,
        bss: entry.mean_bss,
        ece: entry.mean_ece,
        stress: entry.mean_stress_bss,
        trans: entry.mean_transition_bss,
        cf: entry.cf_pass_rate,
      };
    }
    const matching = entry.slices.filter((s) => {
      const tOk = state.track === "composite" || s.track_id === state.track;
      const hOk = state.hz === "combined" || s.horizon === state.hz;
      return tOk && hOk;
    });
    if (!matching.length) {
      return { index: 0, bss: 0, ece: 1, stress: 0, trans: 0, cf: null };
    }
    const avg = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
    const cfVals = matching.map((s) => (s.counterfactual_audit ? s.counterfactual_audit.pass_rate : null)).filter((v) => v !== null);
    return {
      index: avg(matching.map((s) => s.regime_index)),
      bss: avg(matching.map((s) => s.brier_report.bss_vs_session_clim)),
      ece: avg(matching.map((s) => s.ece_top1.ece)),
      stress: avg(matching.map((s) => s.brier_report.stress_murphy.bss_vs_base)),
      trans: avg(matching.map((s) => (s.brier_report.transition_murphy ? s.brier_report.transition_murphy.bss_vs_base : 0))),
      cf: cfVals.length ? avg(cfVals) : null,
    };
  }

  function meanEconDD(entry) {
    const vals = Object.entries(entry.economic_utility || {})
      .filter(([k]) => {
        const [tr, hz] = k.split(":");
        return (state.track === "composite" || tr === state.track) && (state.hz === "combined" || hz === state.hz);
      })
      .map(([, v]) => v.drawdown_reduction_pct);
    return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
  }

  function cohScore(entry) {
    const key = state.track === "composite" ? "overall" : state.track;
    const c = (entry.horizon_coherence || {})[key];
    return c ? c.coherence_score : null;
  }

  function renderRadar(entry) {
    const container = document.getElementById("radar-container");
    const title = document.getElementById("radar-title");
    if (!container || !entry) return;
    title.textContent = `5-Axis Diagnostic Profile — ${entry.metadata.name}`;

    const slices = entry.slices || [];
    const avgAxis = (k) => slices.reduce((acc, s) => acc + s.axes[k], 0) / Math.max(1, slices.length);
    const axes = [
      { label: "Skill", val: avgAxis("skill") },
      { label: "Calibration", val: avgAxis("calibration") },
      { label: "Stress/Trans", val: avgAxis("stress_transition") },
      { label: "Causal CF", val: avgAxis("causal_robustness") },
      { label: "Epistemic", val: avgAxis("epistemic_honesty") },
    ];

    const cx = 175, cy = 145, rMax = 95;
    const n = axes.length;
    const rings = [25, 50, 75, 100].map((pct) => {
      const r = (pct / 100) * rMax;
      const pts = axes.map((_, i) => {
        const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
        return `${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`;
      }).join(" ");
      return `<polygon points="${pts}" fill="none" stroke="#243044" stroke-width="1" />`;
    }).join("");

    const spokes = axes.map((ax, i) => {
      const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
      const x2 = cx + rMax * Math.cos(a);
      const y2 = cy + rMax * Math.sin(a);
      const lx = cx + (rMax + 24) * Math.cos(a);
      const ly = cy + (rMax + 18) * Math.sin(a);
      return `
        <line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#243044" stroke-width="1" />
        <text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" fill="#cbd5e1" font-size="11" text-anchor="middle">${ax.label} (${ax.val.toFixed(0)})</text>
      `;
    }).join("");

    const dataPts = axes.map((ax, i) => {
      const r = (Math.max(0, Math.min(100, ax.val)) / 100) * rMax;
      const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
      return `${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`;
    }).join(" ");

    container.innerHTML = `
      <svg viewBox="0 0 360 285" width="100%" style="max-height:280px;">
        ${rings}
        ${spokes}
        <polygon points="${dataPts}" fill="rgba(56,189,248,0.22)" stroke="#38bdf8" stroke-width="2" />
      </svg>
    `;
  }

  function renderPareto(entries) {
    const container = document.getElementById("pareto-container");
    if (!container || !entries.length) return;
    const w = 420, h = 250, pad = 42;
    const scores = entries.map((e) => sliceValue(e).index);
    const minS = Math.min(40, ...scores) - 2;
    const maxS = Math.max(70, ...scores) + 2;
    const maxCost = Math.max(1.0, ...entries.map((e) => e.pareto.cost_per_1k_usd));

    const dots = entries.map((e) => {
      const cost = e.pareto.cost_per_1k_usd;
      const sc = sliceValue(e).index;
      const x = pad + (cost / maxCost) * (w - 2 * pad);
      const y = h - pad - ((sc - minS) / Math.max(1, maxS - minS)) * (h - 2 * pad);
      const fill = e.metadata.category === "agent_harness" ? "#818cf8" : "#34d399";
      const ring = e.is_pareto_optimal ? 'stroke="#fbbf24" stroke-width="2.5"' : "";
      return `
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6" fill="${fill}" ${ring}>
          <title>${e.metadata.name}: Index ${sc.toFixed(2)}, $${cost.toFixed(2)}/1k</title>
        </circle>
        <text x="${(x + 8).toFixed(1)}" y="${(y + 3).toFixed(1)}" fill="#cbd5e1" font-size="10">${e.metadata.submission_id.slice(0, 18)}</text>
      `;
    }).join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" style="max-height:265px;">
        <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#243044" />
        <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#243044" />
        <text x="${w / 2}" y="${h - 10}" fill="#93a3b8" font-size="11" text-anchor="middle">Inference Cost ($ / 1k Windows)</text>
        <text x="14" y="${h / 2}" fill="#93a3b8" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${h / 2})">Regime Index</text>
        ${dots}
      </svg>
    `;
  }

  function renderDetails(entry) {
    const el = document.getElementById("detail-content");
    if (!el || !entry) return;
    const m = entry.metadata;
    const slicesRows = entry.slices.map((s) => {
      const ci = s.bootstrap_vs_session_clim;
      const ec = entry.economic_utility[`${s.track_id}:${s.horizon}`];
      const cf = s.counterfactual_audit ? `${(s.counterfactual_audit.pass_rate * 100).toFixed(1)}%` : "—";
      return `
        <tr>
          <td>${s.track_id}</td>
          <td>${s.horizon}</td>
          <td class="num">${s.regime_index.toFixed(2)}</td>
          <td class="num">${s.brier_report.multiclass_brier.toFixed(4)}</td>
          <td class="num">${s.brier_report.bss_vs_session_clim >= 0 ? "+" : ""}${s.brier_report.bss_vs_session_clim.toFixed(4)}</td>
          <td class="num">[${ci.ci_low.toFixed(4)}, ${ci.ci_high.toFixed(4)}] (p=${ci.p_value.toFixed(3)})</td>
          <td class="num">${s.ece_top1.ece.toFixed(4)}</td>
          <td class="num">${cf}</td>
          <td class="num">${ec ? ec.drawdown_reduction_pct.toFixed(1) + "%" : "—"}</td>
          <td class="num">${ec ? ec.tail_loss_avoidance_pct.toFixed(1) + "%" : "—"}</td>
        </tr>
      `;
    }).join("");

    el.innerHTML = `
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
        <div>
          <strong>${m.name}</strong>
          <span class="badge mt-${m.method_type}" style="margin-left:8px;">${m.method_label}</span>
          <div class="muted" style="font-size:13px;margin-top:4px;">
            ID: <code>${m.submission_id}</code> · Authors: ${m.authors.join(", ")} · Provider: <code>${m.provider}/${m.model_id}</code> ·
            Verification: <code>${m.verification_status}</code> · Gate A: <code>${(entry.gate_a_pass_rate * 100).toFixed(1)}%</code>
          </div>
        </div>
        <div class="mono" style="font-size:12px;">
          Dataset SHA-256: ${m.dataset_sha256.slice(0, 16)}...
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Track</th><th>Horizon</th><th class="num">Index</th><th class="num">Brier ↓</th><th class="num">BSS</th>
              <th class="num">95% Block-Boot Diff CI</th><th class="num">ECE ↓</th><th class="num">CF Pass</th>
              <th class="num">Econ DD Red</th><th class="num">Stress Tail Avoid</th>
            </tr>
          </thead>
          <tbody>${slicesRows}</tbody>
        </table>
      </div>
    `;
  }

  function render() {
    if (!state.data) return;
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

    const filtered = (state.data.entries || []).filter((e) => {
      if (state.cat !== "all" && e.metadata.category !== state.cat) return false;
      if (state.mt !== "all" && e.metadata.method_type !== state.mt) return false;
      return true;
    });

    filtered.sort((a, b) => {
      const va = sliceValue(a), vb = sliceValue(b);
      if (state.sortKey === "ece") return va.ece - vb.ece;
      if (state.sortKey === "cost") return a.pareto.cost_per_1k_usd - b.pareto.cost_per_1k_usd;
      if (state.sortKey === "lat") return a.pareto.p50_latency_ms - b.pareto.p50_latency_ms;
      if (state.sortKey === "floor") return b.worst_track_index - a.worst_track_index;
      if (state.sortKey === "crypto") return (b.track_indices["crypto-24x7"] || 0) - (a.track_indices["crypto-24x7"] || 0);
      if (state.sortKey === "stocks") return (b.track_indices["tokenized-stocks"] || 0) - (a.track_indices["tokenized-stocks"] || 0);
      if (state.sortKey === "bss") return vb.bss - va.bss;
      if (state.sortKey === "cf") return (vb.cf || 0) - (va.cf || 0);
      if (state.sortKey === "econ") return meanEconDD(b) - meanEconDD(a);
      if (state.sortKey === "coh") return (cohScore(b) || 0) - (cohScore(a) || 0);
      return vb.index - va.index;
    });

    if (!state.selectedId && filtered.length) {
      state.selectedId = filtered[0].metadata.submission_id;
    }
    const selectedEntry = filtered.find((e) => e.metadata.submission_id === state.selectedId) || filtered[0];

    const tbody = document.getElementById("leaderboard-body");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="15" class="muted">No submissions match current division &amp; method-type filters. Open a PR under <code>submissions/</code> to add entries!</td></tr>`;
    } else {
      tbody.innerHTML = filtered.map((e, i) => {
        const sv = sliceValue(e);
        const m = e.metadata;
        const dd = meanEconDD(e);
        const coh = cohScore(e);
        const isSel = selectedEntry && m.submission_id === selectedEntry.metadata.submission_id;
        return `
          <tr class="${isSel ? "selected-row" : ""}" data-id="${m.submission_id}">
            <td>${i + 1}</td>
            <td><strong>${m.name}</strong>${e.is_pareto_optimal ? ' <span title="Pareto Optimal" style="color:#fbbf24;">★</span>' : ""}</td>
            <td><span class="badge mt-${m.method_type}">${m.method_label}</span></td>
            <td>${m.category === "agent_harness" ? "Agent / Harness" : "Models & ML"}</td>
            <td class="num"><strong>${sv.index.toFixed(2)}</strong></td>
            <td class="num">${e.worst_track_index.toFixed(2)}</td>
            <td class="num">${(e.track_indices["crypto-24x7"] || 0).toFixed(2)}</td>
            <td class="num">${(e.track_indices["tokenized-stocks"] || 0).toFixed(2)}</td>
            <td class="num ${sv.bss >= 0 ? "good" : "bad"}">${sv.bss >= 0 ? "+" : ""}${sv.bss.toFixed(4)}</td>
            <td class="num">${sv.ece.toFixed(4)}</td>
            <td class="num">${sv.cf !== null ? (sv.cf * 100).toFixed(1) + "%" : "—"}</td>
            <td class="num">${dd >= 0 ? "+" : ""}${dd.toFixed(1)}%</td>
            <td class="num">${coh !== null ? coh.toFixed(1) : "—"}</td>
            <td class="num">$${e.pareto.cost_per_1k_usd.toFixed(2)}</td>
            <td class="num">${e.pareto.p50_latency_ms.toFixed(2)}</td>
          </tr>
        `;
      }).join("");
      tbody.querySelectorAll("tr[data-id]").forEach((tr) => {
        tr.addEventListener("click", () => {
          state.selectedId = tr.getAttribute("data-id");
          render();
        });
      });
    }
    if (selectedEntry) {
      renderRadar(selectedEntry);
      renderDetails(selectedEntry);
    }
    renderPareto(filtered);
  }

  function renderLive(live) {
    const el = document.getElementById("live-content");
    if (!el) return;
    const pkts = live.latest_packets || [];
    const entries = live.entries || [];
    el.innerHTML = `
      <div class="pill-row" style="margin-bottom:16px;">
        <span class="stat-chip">Status: ${live.status || "initialized"}</span>
        <span class="stat-chip">Live Packets: ${live.n_live_packets || 0}</span>
        <span class="stat-chip">Settled Windows: ${live.n_settled || 0}</span>
      </div>
      <h3>Recent Commit-Before-Close Packets</h3>
      <div class="table-wrap" style="margin-bottom:18px;">
        <table>
          <thead><tr><th>Track</th><th>Horizon</th><th>As-Of UTC</th><th>Settles After UTC</th><th>Status</th><th>Packet Digest</th></tr></thead>
          <tbody>
            ${pkts.length ? pkts.map((p) => `
              <tr>
                <td>${p.track_id}</td><td>${p.horizon}</td><td>${p.as_of_utc}</td><td>${p.settles_after_utc}</td>
                <td>${p.settled ? '<span class="good">Settled</span>' : '<span class="warn">Open / Awaiting Close</span>'}</td>
                <td class="mono">${p.packet_id.slice(0, 14)}...</td>
              </tr>`).join("") : '<tr><td colspan="6" class="muted">No live packets snapshotted yet. Run <code>regimebench live snapshot</code> or trigger GitHub Actions.</td></tr>'}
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
              </tr>`).join("") : '<tr><td colspan="5" class="muted">Awaiting first settled live windows (4h / 24h after initial snapshot).</td></tr>'}
          </tbody>
        </table>
      </div>
    `;
  }

  function wireControls() {
    document.querySelectorAll("#mode-tabs .filter-btn").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#mode-tabs .filter-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.mode = b.dataset.mode;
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
    document.querySelectorAll("#horizon-tabs .filter-btn").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#horizon-tabs .filter-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.hz = b.dataset.hz;
        render();
      })
    );
    document.querySelectorAll("th[data-sort]").forEach((th) =>
      th.addEventListener("click", () => {
        state.sortKey = th.dataset.sort;
        render();
      })
    );
  }

  wireControls();
  fetch("data/leaderboard.json")
    .then((r) => r.json())
    .then((data) => {
      state.data = data;
      const ds = data.dataset || {};
      const pill = document.getElementById("pill-dataset");
      if (pill) {
        pill.textContent = `Dataset: ${ds.dataset_version || "replay-v1"} (${(ds.counts || {}).test_windows || 0} OOS + ${(ds.counts || {}).counterfactual_cases || 0} CF)`;
      }
      render();
    })
    .catch((err) => {
      document.getElementById("leaderboard-body").innerHTML = `<tr><td colspan="15" class="bad">Failed to load data/leaderboard.json: ${err}</td></tr>`;
    });
})();
