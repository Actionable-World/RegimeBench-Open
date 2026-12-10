<p align="center"><img src="site/assets/brand/regimebench-social-card-1280x640.png" alt="RegimeBench-Open" width="100%" /></p>

# RegimeBench-Open

**An open-source, contamination-resistant benchmark for probabilistic market regime forecasting across 24/7 crypto and tokenized US stocks.**

Created by **Thomas & Sean** ([Actionable-World](https://github.com/Actionable-World)).  
**Code License:** Apache-2.0 · **Datasets & Ledgers:** CC-BY-4.0

---

## Why RegimeBench-Open?

Existing financial AI benchmarks usually fall into two traps:
1. **Static QA memorization:** Fixed historical questions already sitting inside LLM pre-training corpora.
2. **Short-window PnL casinos:** 4-hour price direction is ~95% noise; short PnL arenas mostly measure who got lucky on leverage.

**RegimeBench-Open** combines `LiveBench` / `ForecastBench` anti-contamination rigor with deterministic quantitative market physics:
- **Dual-Mode Contamination Immunity:**
  - **`Replay-DeID` (`datasets/replay-v1`):** Historical out-of-sample evaluation (`960` OOS windows + `100` causal stress probes) scrubbed of calendar years, tickers, venues, and raw prices (`audit_no_leakage` enforced), separated from `3,384` training windows by a strict 24h purge gap.
  - **`Live-Commit` (`datasets/live`):** Scheduled 4h GitHub Actions snapshotting SHA-256 commit-before-close forecasts and deterministically settling completed `4h` & `24h` horizons against keyless public market feeds.
- **Two Distinct Real-World Asset Tracks (v1):**
  - **`crypto-24x7`:** `BTC`, `ETH`, `SOL` + perpetual funding + Deribit DVOL (`4.0 bps` friction).
  - **`tokenized-stocks`:** 24/7 Hyperliquid HIP-3 `xyz:XYZ100`, `xyz:NVDA`, `xyz:TSLA`, `xyz:AAPL`, `xyz:META`, `xyz:AMZN` + US equity session structure + public FOMC/CPI/NFP schedules (`6.0 bps` friction).
- **Strict Division & Method-Type Separation:** Never hides weak baselines or blurs bare models vs. multi-agent harnesses. Every submission declares an explicit verified type (`Non-LLM Baseline`, `Non-LLM Algorithm`, `Zero-Shot Model`, `Fair-Prompt LLM`, `Fine-Tuned / Distilled Model`, `Open Agent Harness`, `Proprietary Harness`).
- **Six Evaluation Pillars + `RegimeBench-Micro`:** Normalized **0–100 Regime Index** + **Worst-Track Floor**, **Murphy Decomposition & Top-1 ECE**, **RegimeBench-CF Counterfactual Stress Probes**, **Zero-Parameter Economic Utility Overlay**, **Cross-Horizon Coherence**, **Cost / Latency Pareto Frontier**, plus sub-hour **Execution SLA, Early-Warning Recall, False Alarm, Churn & Quote Protection** metrics over `5m` / `30m` / `1h`.
- **Two-Speed Five-Horizon Architecture (`5m` · `30m` · `1h` · `4h` · `24h`):** Pairs `4h`/`24h` core swing suites with **`RegimeBench-Micro` (`5m` · `30m` · `1h`)** and built-in **Best-Fit Strategy Directives** mapping every horizon and state to concrete execution actions.

---

## Verified `Replay-v1` Baseline Scoreboard

Anchor: **`50.00` = Expanding Past-Only Session Climatology** (`> 50` indicates genuine probabilistic skill).  
Dataset SHA-256: `e96380c904846b18e1abc16f617db037d62484f06e2b86fab876840568f2d56e`

| Rank | System | Division | Method Type | Regime Index (±95% CI) | Floor | Crypto | Tokenized Stocks | 4h | 24h | BSS | ECE ↓ | CF Pass | Econ DD Red | Coherence | $/1k |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Open Hybrid Harness (Claude Sonnet 5.5)** ★ | Agent / Harness | `Open Agent Harness` | **56.44** ±4.2† | **54.14** | **57.04** | **55.83** | **58.06** | **54.81** | **+0.0644** | **0.0617** | **94.0%** | +62.6% | 49.5 | $11.02 |
| 2 | **Walk-Forward GBDT (HistGBM)** ★ | Models & ML | `Non-LLM Algorithm` | **55.33** ±3.1† | 53.07 | 55.77 | 54.89 | 56.23 | 54.44 | +0.0533 | 0.0646 | 23.0% | +57.2% | 49.1 | $0.00 |
| 3 | **Open Hybrid Harness (Codex GPT-6 Luna)** | Agent / Harness | `Open Agent Harness` | **54.54** ±5.4 | 51.74 | 55.51 | 53.57 | 56.61 | 52.46 | +0.0454 | 0.0972 | 82.0% | +62.6% | 49.0 | $13.97 |
| 4 | **EWMA-Markov Filter** ★ | Models & ML | `Non-LLM Baseline` | **53.90** ±5.7 | 50.82 | 54.14 | 53.67 | 56.43 | 51.37 | +0.0390 | 0.1036 | 67.0% | +70.1% | 71.4 | $0.00 |
| 5 | **Open Starter Harness (2-Stage)** ★ | Agent / Harness | `Open Agent Harness` | **52.53** ±5.7 | 49.04 | 53.35 | 51.72 | 55.52 | 49.54 | +0.0253 | 0.1204 | 84.0% | +68.7% | 52.4 | $0.00 |
| 6 | **Claude Sonnet 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **51.19** ±10.1 | 46.83 | 51.69 | 50.70 | 54.25 | 48.14 | +0.0119 | 0.1181 | 80.0% | +71.3% | **82.1** | $7.94 |
| 7 | **Claude Sonnet 5.5 (Zero-Shot)** | Models & ML | `Zero-Shot Model` | **50.05** ±10.0 | 45.32 | 51.93 | 48.18 | 53.62 | 46.48 | +0.0005 | 0.1191 | 74.0% | **+76.5%** | 81.7 | $7.92 |
| 8 | **Session Climatology (Anchor)** | Models & ML | `Non-LLM Baseline` | **50.00** ±0.0 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | +0.0000 | 0.1218 | 6.0% | +60.8% | 50.0 | $0.00 |
| 9 | **Claude Opus 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **47.84** ±11.1 | 43.44 | 47.11 | 48.57 | 51.29 | 44.39 | -0.0216 | 0.1444 | 79.0% | +68.5% | 81.6 | $16.25 |
| 10 | **Global Climatology (Past-Only)** | Models & ML | `Non-LLM Baseline` | **47.52** ±4.4 | 42.98 | 49.86 | 45.17 | 46.35 | 48.68 | -0.0248 | 0.1092 | 0.0% | +63.4% | 48.8 | $0.00 |
| 11 | **Codex GPT-6 Luna (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **41.85** ±11.4 | 37.74 | 38.59 | 45.12 | 43.85 | 39.86 | -0.0815 | 0.2030 | 85.0% | +63.7% | 80.7 | $12.31 |

> **Calibration Paradox Solved Cross-Lab (`Open Hybrid Harness`):** Bare frontier LLMs excel at causal stress physics (`80–85%` CF Pass) yet lose to `Walk-Forward GBDT (55.33)` on Brier Index (`41.85–51.19`) due to overconfident calibration (`ECE 0.118–0.203`). Our open-source **`Open Hybrid Harness`** (`--prompt-mode hybrid-harness`) delivers large cross-lab gains across both providers — lifting **`Claude Sonnet 5.5`** from `51.19 -> 56.44` (**#1**, `0.0617` ECE, `94.0%` CF Pass) and **`Codex GPT-6 Luna`** by **`+12.69` Index** (`41.85 -> 54.54`, **#3**, `0.0972` ECE, `82.0%` CF Pass).  
> Live portal: **[https://actionable-world.github.io/RegimeBench-Open/](https://actionable-world.github.io/RegimeBench-Open/)**. Run `scripts/run_frontier_cli_baselines.sh` or `scripts/run_frontier_baselines.sh` to evaluate additional models.

---

## Verified `RegimeBench-Micro` Scoreboard (`5m` · `30m` · `1h` — `Replay-Micro-v1`)

1,200 OOS sub-hour windows (`1m`/`5m` real Hyperliquid feeds + 6 microstructure signals) + 150 CF stress probes. Dataset SHA-256: `ff9916548cb92ef2`. Full breakdown: [`LEADERBOARD_MICRO.md`](LEADERBOARD_MICRO.md).

| Rank | System | Division | Method Type | Regime Index (±95% CI) | Floor | 5m | 30m | 1h | CF Pass | p95 ms | Stress Rec | FAR | Churn | Micro Ready |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Open Hybrid Micro Harness (Stat Core + Claude 1h)** ★ | Agent / Harness | `Open Agent Harness` | **60.23** ±6.7† | **51.34** | **53.83** | 63.64 | **63.22** | 88.7% | 2654.57 | 78.0% | 10.0% | 0.59x | 78.2 |
| 2 | **EWMA-Markov Filter** ★ | Models & ML | `Non-LLM Baseline` | **59.66** ±6.5† | 50.99 | 53.61 | 63.28 | 62.08 | 83.3% | 0.00 | 79.8% | 9.4% | 0.52x | **78.4** |
| 3 | **Hawkes Intensity & OFI Filter** | Models & ML | `Non-LLM Algorithm` | **59.18** ±8.3† | 48.49 | 51.69 | **64.02** | 61.84 | 84.0% | 0.01 | 73.2% | 12.5% | 0.63x | 76.4 |
| 4 | **Open Hybrid Micro Harness (Stat Core + Codex 1h)** ★ | Agent / Harness | `Open Agent Harness` | **58.54** ±7.3† | 47.60 | **53.83** | 63.64 | 58.13 | 86.7% | 5606.06 | 78.6% | 11.4% | 0.56x | 72.9 |
| 5 | **Open Starter Harness (2-Stage Reference)** ★ | Agent / Harness | `Open Agent Harness` | **57.60** ±5.9† | 49.74 | 51.76 | 60.76 | 60.27 | 91.3% | 0.01 | **84.4%** | 12.9% | 0.45x | 78.0 |
| 6 | **Walk-Forward GBDT (HistGBM)** | Models & ML | `Non-LLM Algorithm` | **54.63** ±3.9† | 50.80 | 51.43 | 56.89 | 55.57 | 23.3% | 0.00 | 81.8% | **3.2%** | 0.35x | 77.7 |
| 7 | **Claude Sonnet 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **52.67** ±11.1 | 31.39 | 40.49 | 57.42 | 60.10 | **96.0%** | 2202.91 | 58.1% | 10.3% | 0.92x | 54.5 |
| 8 | **Walk-Forward Regularized Logistic (L2)** | Models & ML | `Non-LLM Algorithm` | **51.02** ±8.3 | 45.34 | 45.65 | 56.68 | 50.72 | 36.7% | 0.11 | 82.5% | 7.8% | 0.65x | 75.7 |
| 9 | **Session Climatology (Anchor)** | Models & ML | `Non-LLM Baseline` | **50.00** ±0.0 | 50.00 | 50.00 | 50.00 | 50.00 | 10.0% | 0.00 | 66.4% | 7.0% | 0.09x | 72.2 |
| 10 | **Global Climatology (Past-Only)** | Models & ML | `Non-LLM Baseline` | **44.68** ±6.1 | 38.33 | 43.20 | 46.04 | 44.79 | 6.0% | 0.00 | 52.4% | 0.0% | 0.00x | 68.3 |

> **Latency-Tiered Micro Finding:** Calling bare **Claude Sonnet 5.5 (Fair-Prompt)** directly on `5m`/`30m` fails sub-second execution SLAs (`p95 2202.91ms` vs `200ms`/`500ms`) and drops `5m` to **40.49** (`Micro Ready 54.5` at `$8.40/1k`), whereas on `1h` (`<= 5,000ms` SLA) Claude reaches **60.10** and `96.0%` CF. Pairing sub-ms statistical ensembles on `5m`/`30m` with selective Stage-2 `1h` reasoning lifts **`Open Hybrid Micro Harness`** to **#1 (`60.23`, Claude `1h` p95 `2654.57ms`, `Micro Ready 78.2`, `$2.44/1k`)** and **#4 (`58.54`, Codex `1h` p95 `5606.06ms`, `Micro Ready 72.9`, `$2.22/1k`)**, ahead of `Open Starter Harness (57.60)` and `Walk-Forward GBDT (54.63)`.

### Horizon Best-Fit Strategy & Model Tier Guide

| Horizon | Best-Fit Strategies | Latency SLA (p95) | Recommended Model Tier |
|---|---|---:|---|
| `5m` | Market-making spread skew, child-order routing, toxicity circuit breaker | `<= 200 ms` | Fast Micro ML (`hawkes-micro`, `ewma-markov`, GBDT) |
| `30m` | Intraday breakout vs. MR switching, US open repricing shield, TWAP/VWAP | `<= 500 ms` | Fast Intraday ML / Event-Triggered LLM |
| `1h` | Hourly TWAP/VWAP pacing, hourly regime allocator, pre-event risk taper | `<= 5,000 ms` | Hybrid Micro-Stat + Agent / LLM Climate |
| `4h` | Systematic CTA/MR meta-allocator, 08:30 ET macro governor, funding rebalance | `<= 10,000 ms` | Hybrid Causal Stat + Multi-Agent Harness |
| `24h` | Portfolio VaR/gross targeting, multi-session carry & DVOL hedging, weekend gate | `<= 15,000 ms` | Walk-Forward ML + Macro Event Overlay |

---

## Quickstart

### 1. Install & Check Locally
```bash
uv sync --extra dev
bash scripts/check.sh
```

### 2. Evaluate an LLM, Authenticated Local CLI, MLX / Ollama Model, or Custom Python Agent
```bash
# Option A: Resumable spaced-batch evaluation via local authenticated CLI (`claude` / `codex`)
uv run regimebench eval \
  --dataset datasets/replay-v1 \
  --submission-id my_cli_fair \
  --adapter claude-cli \
  --model sonnet \
  --prompt-mode fair \
  --batch-size 10 \
  --concurrency 4 \
  --authors "YourName" \
  --out submissions/community/my_cli_fair

# Option B: Single-pass Fair-Prompt LLM via OpenRouter API key
export OPENROUTER_API_KEY="sk-or-..."
uv run regimebench eval \
  --dataset datasets/replay-v1 \
  --submission-id my_model_fair \
  --adapter openrouter \
  --model anthropic/claude-sonnet-4 \
  --prompt-mode fair \
  --authors "YourName" \
  --out submissions/community/my_model_fair

# Option C: Local Apple Silicon / OpenAI-compatible MLX endpoint (`mlx_lm.server` / `vllm-mlx`)
uv run regimebench eval \
  --dataset datasets/replay-v1 \
  --submission-id my_mlx_fair \
  --adapter mlx \
  --base-url http://127.0.0.1:8080/v1/chat/completions \
  --model mlx-community/Qwen3-32B-4bit \
  --prompt-mode fair \
  --authors "YourName" \
  --out submissions/community/my_mlx_fair

# Independently verify checksums, Gate A citations & recomputed scores
uv run regimebench verify submissions/community/my_model_fair

# Rebuild static portal JSON & Markdown leaderboards
uv run regimebench leaderboard build --submissions submissions --dataset datasets/replay-v1
uv run regimebench leaderboard build --submissions submissions --dataset datasets/replay-micro-v1 --out-json site/data/leaderboard_micro.json --out-md LEADERBOARD_MICRO.md

# Collect & evaluate RegimeBench-Micro baselines
uv run regimebench collect-micro --output datasets/replay-micro-v1
uv run regimebench eval --dataset datasets/replay-micro-v1 --baseline hawkes-micro --submission-id hawkes_micro --out submissions/micro/hawkes_micro
```

### 3. Preview the 5-Page Interactive Public Research Portal
```bash
python3 -m http.server 8080 --directory site
# Open http://localhost:8080/ (Leaderboard, Methodology, Use Cases, Roadmap, Research Report)
```

---

## Documentation & Launch Materials
- Interactive Web Portal (`site/`): [`index.html`](site/index.html) · [`methodology.html`](site/methodology.html) · [`research.html`](site/research.html) · [`use-cases.html`](site/use-cases.html) · [`roadmap.html`](site/roadmap.html) · [Live Site ↗](https://actionable-world.github.io/RegimeBench-Open/)
- Editorial Plan & Templates: [`docs/editorial/editorial-plan-and-post-templates.md`](docs/editorial/editorial-plan-and-post-templates.md)
- Technical Specs: [`docs/methodology.md`](docs/methodology.md) · [`docs/tracks.md`](docs/tracks.md) · [`docs/submissions.md`](docs/submissions.md)
- Launch Kit: [`docs/launch/flagship-technical-report.md`](docs/launch/flagship-technical-report.md) · [`docs/launch/x-twitter-thread.md`](docs/launch/x-twitter-thread.md) · [`docs/launch/hn-reddit-announcement.md`](docs/launch/hn-reddit-announcement.md) · [`docs/launch/hf-dataset-card.md`](docs/launch/hf-dataset-card.md)

## Citation
```bibtex
@software{thomas_sean_2026_regimebench_open,
  title   = {RegimeBench-Open: A Contamination-Resistant Benchmark for Probabilistic Market Regime Forecasting Across Crypto and Tokenized Equities},
  author  = {Thomas and Sean},
  year    = {2026},
  url     = {https://github.com/Actionable-World/RegimeBench-Open},
  license = {Apache-2.0}
}
```
