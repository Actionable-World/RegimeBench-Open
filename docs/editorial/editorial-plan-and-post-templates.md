# Editorial Plan & Release Post Templates (`RegimeBench-Open`)

**Authors:** Thomas & Sean (Actionable-World)  
**Benchmark Portal:** `https://actionable-world.github.io/RegimeBench-Open/research.html`  
**Editorial Style Reference:** Google Research Blog (structured abstract, problem/design narrative, reproducible architectural diagrams, verified empirical breakdowns, clear limitations, BibTeX + quickstart reproducibility).

---

## 1. Publication Strategy & Release Cadence

RegimeBench-Open separates communications into four recurring series so announcements match verifiable engineering milestones rather than marketing hype:

| Series | Trigger Condition | Primary Audience | Published Artifact Path |
|---|---|---|---|
| **Wave 1: Core Design & Launch** | Initial v0.1 release & major benchmark upgrades (`v0.2` tracks, new probes) | Quant Researchers, AI Eval Labs | `site/posts/introducing-regimebench-open.html`, `methodology-tracks-and-physics-labels.html`, `use-scenarios-quant-and-agent-harnesses.html` |
| **Series A: Model Releases & Sweeps** | New foundation model or distilled open-weights submission completes full `1,060`-item `Replay-v1` + `regimebench verify` | Foundation Model Teams, Distillation Teams | `site/posts/frontier-sweep-v01-claude-and-codex.html` (and subsequent `v0.x` sweeps) |
| **Series B: Agentic Harness Breakthroughs** | Any `Open Agent Harness` or `Proprietary Harness` beats **`Walk-Forward GBDT` (`> 55.33` Index)** *while* keeping **`RegimeBench-CF >= 85%`** and `Gate A = 100%` | Agent Architects, Autonomous Systems Researchers | `site/posts/harness-breakthrough-<name>.html` (use Template A below) |
| **Series C: Prospective Live Season Audits** | Every 90 days (Q1/Q2/Q3/Q4 `RegimeBench-Live` settlement) | All Stakeholders (Drift & Contamination Verification) | `site/posts/live-season-<quarter>.html` (use Template C below) |

---

## 2. How to Publish a New Article on the Web Portal (3 Steps)

1. Copy the desired template below to build a new HTML page under `site/posts/<slug>.html` using `<body data-page="research" data-base="../">`, `<link rel="stylesheet" href="../styles.css" />`, `<script src="../nav.js"></script>`, sticky TOC sidebar (`.toc-sidebar`), and `.article-prose`.
2. Register the post metadata object inside [`site/data/posts.json`](../../site/data/posts.json) (`status: "published"`), which automatically:
   - Surfaces the article on [`site/research.html`](../../site/research.html) and the [`site/index.html`](../../site/index.html) Featured Posts strip, and
   - Indexes the article inside the global `⌘K` Command Palette (`site/nav.js`).
3. Verify formatting, attribution, relative links, and zero proprietary internal strings via `bash scripts/check.sh`.

---

## 3. Template A — Agentic Harness Breakthrough Post

Use this blueprint whenever a new multi-stage deliberation, calibration, tool-use, or critic-refinement harness pushes the RegimeBench-Open frontier:

```markdown
---
title: "<Harness Name>: <Key Innovation> Achieves <Index> Regime Index and <CF>% Stress Robustness"
category: "Model & Harness Releases"
authors: "Thomas & Sean (and contributing authors)"
tags: ["agent-harness", "harness-lift", "calibration", "replay-v1"]
---

### Abstract
Summarize: (1) what bottleneck the harness solves (e.g., 24h over-confidence, transition hazard lag, or tabular stress saturation), (2) base model(s) used under the hood, and (3) exact headline Regime Index (`XX.XX`), ECE (`0.XXXX`), CF Pass (`XX.X%`), and Harness Lift (`+ΔIndex` vs base `Fair-Prompt LLM`).

### 1. Harness Architecture & Stage Design
Include an SVG pipeline diagram showing:
- Input ingestion (`MarketPacket`: microstructure + exogenous + semantic events)
- Intermediate reasoning / tool calls / critic loops (e.g., Analyst vs. Skeptic JSD disagreement)
- Post-hoc calibration / prior anchoring & citation grounding (Gate A `[sig:<id>]`)

### 2. Verified Scorecard & Direct Harness Lift (`ΔBSS / ΔECE / ΔCF`)
Compare three rows on the exact same base model:
1. Base `Zero-Shot Model` (`prompt-mode raw`)
2. Base `Fair-Prompt LLM` (`prompt-mode fair`)
3. New `Open Agent Harness` (this work)
Plus `Walk-Forward GBDT (HistGBM)` as the Non-LLM bar across Composite, Floor, Crypto, Tokenized Stocks, 4h, 24h, ECE, CF Pass, Econ DD Red, Coherence, `$/1k`, and `p50 ms`.

### 3. Component Ablation Study
Report marginal delta when removing each stage individually (e.g., without Skeptic damping, without horizon-conditioned priors, without uncertainty scaling).

### 4. Error & Failure Mode Audit
Inspect residual mistakes across the 4 `(track, horizon)` slices: reliability curve calibration tails, transition vs. dwell errors, and latency/cost tradeoffs.

### 5. Reproducibility Receipt
Exact command, submission directory SHA-256 (`regimebench verify`), code commit, and BibTeX.
```

---

## 4. Template B — Foundation or Distilled Model Release Post

Use this blueprint when publishing a major frontier checkpoint or distilled open-weights model sweep:

```markdown
---
title: "Evaluating <Model Name / Release> on RegimeBench-Open: Calibration, Causal Stress, and Cost Pareto"
category: "Model & Harness Releases"
authors: "Thomas & Sean"
tags: ["model-eval", "calibration", "pareto-frontier"]
---

### Abstract
Headline position on the `Models & ML` division (`Zero-Shot Model`, `Fair-Prompt LLM`, or `Fine-Tuned / Distilled Model`), key finding across Crypto vs. Tokenized Stocks and `4h` vs. `24h`, and cost/latency footprint.

### 1. Evaluation Setup & Anti-Contamination Guarantees
Specify adapter (`openrouter` / `ollama` / `claude-cli` / `codex-cli`), prompt mode, isolated modular-stride batching settings (`batch_size`, `concurrency`), and Gate A pass rate (`100.0%`).

### 2. Dual-Track & Dual-Horizon Performance Breakdown
Hydrate exact verified numbers from `site/data/leaderboard.json` showing:
- Index ± 95% block-bootstrap CI against `Session Climatology` (`50.00`)
- Crypto `4h`/`24h` vs. Tokenized Stocks `4h`/`24h`
- 10-bin calibration reliability curve comparison against the previous tier or GBDT

### 3. Cost / Latency Pareto Shift
Document whether the model establishes a new Pareto-optimal point (★) on Index vs. `$/1k` windows and `p50` latency.

### 4. Run Command
Exact `uv run regimebench eval` + `regimebench verify` snippet.
```

---

## 5. Template C — Quarterly Prospective `RegimeBench-Live` Season Audit

Use this blueprint at the close of each 90-day live season:

```markdown
---
title: "RegimeBench-Live <Quarter Year> Audit: Zero-Hindsight Prospective Settlement Over <N> Windows"
category: "Announcement"
authors: "Thomas & Sean"
tags: ["live-commit", "prospective-eval", "audit"]
---

### Abstract
Total live 4h and 24h windows settled deterministically across `crypto-24x7` and `tokenized-stocks`, total valid cryptographic SHA-256 commits (`<= as_of_utc + 15m`), and live vs. `Replay-v1` rank correlation.

### 1. Prospective Rank Stability vs. Replay-v1
Did models winning on de-identified `Replay-v1` sustain their edge out-of-time during live macro prints, earnings weeks, and sudden crypto volatility spikes?

### 2. Notable Real-World Macro & Volatility Case Studies
Walk through 2–3 settled high-signal windows (CPI/FOMC 8:30 ET prints, weekend equity closures vs. Sunday night crypto moves) showing what top systems vs. stragglers predicted before horizon close.
```
