# RegimeBench-Micro Leaderboard (`5m` · `30m` · `1h`)

- **Dataset:** `replay-micro-v1` (`sha256:ff9916548cb92ef2...`)  
- **Tracks:** `crypto-24x7` (2026-11-21 00:50 .. 2026-12-08 06:50), `tokenized-stocks` (2026-11-21 00:50 .. 2026-12-08 06:50)  
- **Horizons:** `5m`, `30m`, `1h` (equal-weight composite; anchor `50.0 = Session Climatology`)  
- **Authors:** Thomas & Sean  

## Method-Type Classification Legend

| Label | Category | Description |
|---|---|---|
| `Non-LLM Baseline` | Models & ML | Empirical climatology, session-bucket priors, EWMA-Markov filters |
| `Non-LLM Algorithm` | Models & ML | Strictly walk-forward tabular ML (GBDT / HistGBM / Hawkes / Logistic L2) |
| `Zero-Shot Model` | Models & ML | Raw LLM evaluated with minimal schema-only prompt |
| `Fair-Prompt LLM` | Models & ML | Single-pass LLM using the standardized open domain rubric |
| `Fine-Tuned / Distilled Model` | Models & ML | Domain fine-tuned or distilled local model weights |
| `Open Agent Harness` | Agent / Harness | Multi-step agentic/deliberation/calibration scaffold with public code & prompts |
| `Proprietary Harness` | Agent / Harness | Closed-source scaffold verified via Live commit-before-close + trace audits |

## All Verified Submissions (Composite Ranking)

| Rank | System | Category | Method Type | Regime Index (±95% CI) | Floor | Crypto | Tokenized Stocks | 5m | 30m | 1h | BSS | ECE | CF Pass | Econ DD | p95 ms | Stress Rec | FAR | Churn | Micro Ready |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Open Hybrid Micro Harness (Stat Core + Claude 1h)** ★ | Agent / Harness | `Open Agent Harness` | **60.23** ±6.7† | 51.34 | 63.57 | 56.89 | 53.83 | 63.64 | 63.22 | +0.1023 | 0.0924 | 88.7% | +74.1% | 2654.57 | 78.0% | 10.0% | 0.59x | **78.2** |
| 2 | **EWMA-Markov Filter** ★ | Models & ML | `Non-LLM Baseline` | **59.66** ±6.5† | 50.99 | 62.85 | 56.47 | 53.61 | 63.28 | 62.08 | +0.0966 | 0.0670 | 83.3% | +74.9% | 0.00 | 79.8% | 9.4% | 0.52x | **78.4** |
| 3 | **Hawkes Intensity & OFI Filter** | Models & ML | `Non-LLM Algorithm` | **59.18** ±8.3† | 48.49 | 63.96 | 54.41 | 51.69 | 64.02 | 61.84 | +0.0918 | 0.1016 | 84.0% | +75.0% | 0.01 | 73.2% | 12.5% | 0.63x | **76.4** |
| 4 | **Open Hybrid Micro Harness (Stat Core + Codex 1h)** ★ | Agent / Harness | `Open Agent Harness` | **58.54** ±7.3† | 47.60 | 62.76 | 54.31 | 53.83 | 63.64 | 58.13 | +0.0854 | 0.1006 | 86.7% | +74.8% | 5606.06 | 78.6% | 11.4% | 0.56x | **72.9** |
| 5 | **Open Starter Harness (2-Stage Reference)** ★ | Agent / Harness | `Open Agent Harness` | **57.60** ±5.9† | 49.74 | 61.31 | 53.88 | 51.76 | 60.76 | 60.27 | +0.0760 | 0.0894 | 91.3% | +73.2% | 0.01 | 84.4% | 12.9% | 0.45x | **78.0** |
| 6 | **Walk-Forward GBDT (HistGBM)** | Models & ML | `Non-LLM Algorithm` | **54.63** ±3.9† | 50.80 | 54.56 | 54.70 | 51.43 | 56.89 | 55.57 | +0.0463 | 0.0720 | 23.3% | +70.1% | 0.00 | 81.8% | 3.2% | 0.35x | **77.7** |
| 7 | **Claude Sonnet 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **52.67** ±11.1 | 31.39 | 51.52 | 53.82 | 40.49 | 57.42 | 60.10 | +0.0267 | 0.1142 | 96.0% | +67.6% | 2202.91 | 58.1% | 10.3% | 0.92x | **54.5** |
| 8 | **Walk-Forward Regularized Logistic (L2)** | Models & ML | `Non-LLM Algorithm` | **51.02** ±8.3 | 45.34 | 52.54 | 49.50 | 45.65 | 56.68 | 50.72 | +0.0102 | 0.0955 | 36.7% | +63.6% | 0.11 | 82.5% | 7.8% | 0.65x | **75.7** |
| 9 | **Session Climatology (Index 50.0 Anchor)** | Models & ML | `Non-LLM Baseline` | **50.00** ±0.0 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | +0.0000 | 0.0435 | 10.0% | +72.1% | 0.00 | 66.4% | 7.0% | 0.09x | **72.2** |
| 10 | **Global Climatology (Expanding Past-Only)** | Models & ML | `Non-LLM Baseline` | **44.68** ±6.1 | 38.33 | 48.88 | 40.47 | 43.20 | 46.04 | 44.79 | -0.0532 | 0.0494 | 6.0% | +72.9% | 0.00 | 52.4% | 0.0% | 0.00x | **68.3** |

## Track A — Models & ML

| Rank | System | Category | Method Type | Regime Index (±95% CI) | Floor | Crypto | Tokenized Stocks | 5m | 30m | 1h | BSS | ECE | CF Pass | Econ DD | p95 ms | Stress Rec | FAR | Churn | Micro Ready |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **EWMA-Markov Filter** ★ | Models & ML | `Non-LLM Baseline` | **59.66** ±6.5† | 50.99 | 62.85 | 56.47 | 53.61 | 63.28 | 62.08 | +0.0966 | 0.0670 | 83.3% | +74.9% | 0.00 | 79.8% | 9.4% | 0.52x | **78.4** |
| 2 | **Hawkes Intensity & OFI Filter** | Models & ML | `Non-LLM Algorithm` | **59.18** ±8.3† | 48.49 | 63.96 | 54.41 | 51.69 | 64.02 | 61.84 | +0.0918 | 0.1016 | 84.0% | +75.0% | 0.01 | 73.2% | 12.5% | 0.63x | **76.4** |
| 3 | **Walk-Forward GBDT (HistGBM)** | Models & ML | `Non-LLM Algorithm` | **54.63** ±3.9† | 50.80 | 54.56 | 54.70 | 51.43 | 56.89 | 55.57 | +0.0463 | 0.0720 | 23.3% | +70.1% | 0.00 | 81.8% | 3.2% | 0.35x | **77.7** |
| 4 | **Claude Sonnet 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **52.67** ±11.1 | 31.39 | 51.52 | 53.82 | 40.49 | 57.42 | 60.10 | +0.0267 | 0.1142 | 96.0% | +67.6% | 2202.91 | 58.1% | 10.3% | 0.92x | **54.5** |
| 5 | **Walk-Forward Regularized Logistic (L2)** | Models & ML | `Non-LLM Algorithm` | **51.02** ±8.3 | 45.34 | 52.54 | 49.50 | 45.65 | 56.68 | 50.72 | +0.0102 | 0.0955 | 36.7% | +63.6% | 0.11 | 82.5% | 7.8% | 0.65x | **75.7** |
| 6 | **Session Climatology (Index 50.0 Anchor)** | Models & ML | `Non-LLM Baseline` | **50.00** ±0.0 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | +0.0000 | 0.0435 | 10.0% | +72.1% | 0.00 | 66.4% | 7.0% | 0.09x | **72.2** |
| 7 | **Global Climatology (Expanding Past-Only)** | Models & ML | `Non-LLM Baseline` | **44.68** ±6.1 | 38.33 | 48.88 | 40.47 | 43.20 | 46.04 | 44.79 | -0.0532 | 0.0494 | 6.0% | +72.9% | 0.00 | 52.4% | 0.0% | 0.00x | **68.3** |

## Track B — Agent / Harness

| Rank | System | Category | Method Type | Regime Index (±95% CI) | Floor | Crypto | Tokenized Stocks | 5m | 30m | 1h | BSS | ECE | CF Pass | Econ DD | p95 ms | Stress Rec | FAR | Churn | Micro Ready |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Open Hybrid Micro Harness (Stat Core + Claude 1h)** ★ | Agent / Harness | `Open Agent Harness` | **60.23** ±6.7† | 51.34 | 63.57 | 56.89 | 53.83 | 63.64 | 63.22 | +0.1023 | 0.0924 | 88.7% | +74.1% | 2654.57 | 78.0% | 10.0% | 0.59x | **78.2** |
| 2 | **Open Hybrid Micro Harness (Stat Core + Codex 1h)** ★ | Agent / Harness | `Open Agent Harness` | **58.54** ±7.3† | 47.60 | 62.76 | 54.31 | 53.83 | 63.64 | 58.13 | +0.0854 | 0.1006 | 86.7% | +74.8% | 5606.06 | 78.6% | 11.4% | 0.56x | **72.9** |
| 3 | **Open Starter Harness (2-Stage Reference)** ★ | Agent / Harness | `Open Agent Harness` | **57.60** ±5.9† | 49.74 | 61.31 | 53.88 | 51.76 | 60.76 | 60.27 | +0.0760 | 0.0894 | 91.3% | +73.2% | 0.01 | 84.4% | 12.9% | 0.45x | **78.0** |

## Horizon Best-Fit Strategy & Model Tier Guide

| Horizon | Scenario Focus | Latency SLA (p95) | Recommended Model Tier | Best-Fit Strategies |
|---|---|---:|---|---|
| `5m` | 5m Execution Microstructure | `<= 200 ms` | Fast Micro ML (Hawkes / L2 Logistic / GBDT, <200ms) | Market-making spread & skew modulation (widen/pull quotes on STRESS); Child-order execution routing (aggressive vs passive TWAP slicing); Short-interval inventory & liquidation-toxicity circuit breaker |
| `30m` | 30m Intraday Scalping & Open | `<= 500 ms` | Fast Intraday ML / Event-Triggered LLM (<500ms) | Intraday breakout vs mean-reversion sleeve switching; Session-open & macro-print repricing shield (30m risk gate); Dynamic TWAP / VWAP execution pacing over half-hour slices |
| `1h` | 1h Hourly Climate & TWAP | `<= 5000 ms` | Hybrid Micro-Stat + Agent / LLM Climate Overlay (<5s) | Multi-asset hourly TWAP / VWAP scheduling & execution urgency control; Hourly trend-following vs mean-reversion regime allocator; Pre-event risk tapering ahead of US macro releases & RTH open |

_★ marks non-dominated entries on the Skill / Cost / Latency Pareto frontier within their category._  
_† marks mean 95% block-bootstrap lower CI bound > 50.00 (`block_len=6`, `n_boot=1,000` vs. Session Climatology)._
