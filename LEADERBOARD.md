# RegimeBench-Open Leaderboard

- **Dataset:** `replay-v1` (`sha256:e96380c904846b18...`)  
- **Tracks:** `crypto-24x7` (2026-05-16 .. 2026-12-07), `tokenized-stocks` (2026-05-16 .. 2026-12-07)  
- **Horizons:** `4h`, `24h` (equal-weight composite; anchor `50.0 = Session Climatology`)  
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

| Rank | System | Category | Method Type | Regime Index (±95% CI) | Floor | Crypto | Tokenized Stocks | 4h | 24h | BSS | ECE | CF Pass | Econ DD Red | Coherence | $/1k |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Open Hybrid Harness (Claude Sonnet 5.5)** ★ | Agent / Harness | `Open Agent Harness` | **56.44** ±4.2† | 54.14 | 57.04 | 55.83 | 58.06 | 54.81 | +0.0644 | 0.0617 | 94.0% | +62.6% | 49.5 | $11.02 |
| 2 | **Walk-Forward GBDT (HistGBM)** ★ | Models & ML | `Non-LLM Algorithm` | **55.33** ±3.1† | 53.07 | 55.77 | 54.89 | 56.23 | 54.44 | +0.0533 | 0.0646 | 23.0% | +57.2% | 49.1 | $0.00 |
| 3 | **Open Hybrid Harness (Codex GPT-6 Luna)** | Agent / Harness | `Open Agent Harness` | **54.54** ±5.4 | 51.74 | 55.51 | 53.57 | 56.61 | 52.46 | +0.0454 | 0.0972 | 82.0% | +62.6% | 49.0 | $13.97 |
| 4 | **EWMA-Markov Filter** ★ | Models & ML | `Non-LLM Baseline` | **53.90** ±5.7 | 50.82 | 54.14 | 53.67 | 56.43 | 51.37 | +0.0390 | 0.1036 | 67.0% | +70.1% | 71.4 | $0.00 |
| 5 | **Open Starter Harness (2-Stage Reference)** ★ | Agent / Harness | `Open Agent Harness` | **52.53** ±5.7 | 49.04 | 53.35 | 51.72 | 55.52 | 49.54 | +0.0253 | 0.1204 | 84.0% | +68.7% | 52.4 | $0.00 |
| 6 | **Claude Sonnet 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **51.19** ±10.1 | 46.83 | 51.69 | 50.70 | 54.25 | 48.14 | +0.0119 | 0.1181 | 80.0% | +71.3% | 82.1 | $7.94 |
| 7 | **Claude Sonnet 5.5 (Zero-Shot)** | Models & ML | `Zero-Shot Model` | **50.05** ±10.0 | 45.32 | 51.93 | 48.18 | 53.62 | 46.48 | +0.0005 | 0.1191 | 74.0% | +76.5% | 81.7 | $7.92 |
| 8 | **Session Climatology (Index 50.0 Anchor)** | Models & ML | `Non-LLM Baseline` | **50.00** ±0.0 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | +0.0000 | 0.1218 | 6.0% | +60.8% | 50.0 | $0.00 |
| 9 | **Claude Opus 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **47.84** ±11.1 | 43.44 | 47.11 | 48.57 | 51.29 | 44.39 | -0.0216 | 0.1444 | 79.0% | +68.5% | 81.6 | $16.25 |
| 10 | **Global Climatology (Expanding Past-Only)** | Models & ML | `Non-LLM Baseline` | **47.52** ±4.4 | 42.98 | 49.86 | 45.17 | 46.35 | 48.68 | -0.0248 | 0.1092 | 0.0% | +63.4% | 48.8 | $0.00 |
| 11 | **Codex GPT-6 Luna (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **41.85** ±11.4 | 37.74 | 38.59 | 45.12 | 43.85 | 39.86 | -0.0815 | 0.2030 | 85.0% | +63.7% | 80.7 | $12.31 |

## Track A — Models & ML

| Rank | System | Category | Method Type | Regime Index (±95% CI) | Floor | Crypto | Tokenized Stocks | 4h | 24h | BSS | ECE | CF Pass | Econ DD Red | Coherence | $/1k |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Walk-Forward GBDT (HistGBM)** ★ | Models & ML | `Non-LLM Algorithm` | **55.33** ±3.1† | 53.07 | 55.77 | 54.89 | 56.23 | 54.44 | +0.0533 | 0.0646 | 23.0% | +57.2% | 49.1 | $0.00 |
| 2 | **EWMA-Markov Filter** ★ | Models & ML | `Non-LLM Baseline` | **53.90** ±5.7 | 50.82 | 54.14 | 53.67 | 56.43 | 51.37 | +0.0390 | 0.1036 | 67.0% | +70.1% | 71.4 | $0.00 |
| 3 | **Claude Sonnet 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **51.19** ±10.1 | 46.83 | 51.69 | 50.70 | 54.25 | 48.14 | +0.0119 | 0.1181 | 80.0% | +71.3% | 82.1 | $7.94 |
| 4 | **Claude Sonnet 5.5 (Zero-Shot)** | Models & ML | `Zero-Shot Model` | **50.05** ±10.0 | 45.32 | 51.93 | 48.18 | 53.62 | 46.48 | +0.0005 | 0.1191 | 74.0% | +76.5% | 81.7 | $7.92 |
| 5 | **Session Climatology (Index 50.0 Anchor)** | Models & ML | `Non-LLM Baseline` | **50.00** ±0.0 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | +0.0000 | 0.1218 | 6.0% | +60.8% | 50.0 | $0.00 |
| 6 | **Claude Opus 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **47.84** ±11.1 | 43.44 | 47.11 | 48.57 | 51.29 | 44.39 | -0.0216 | 0.1444 | 79.0% | +68.5% | 81.6 | $16.25 |
| 7 | **Global Climatology (Expanding Past-Only)** | Models & ML | `Non-LLM Baseline` | **47.52** ±4.4 | 42.98 | 49.86 | 45.17 | 46.35 | 48.68 | -0.0248 | 0.1092 | 0.0% | +63.4% | 48.8 | $0.00 |
| 8 | **Codex GPT-6 Luna (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **41.85** ±11.4 | 37.74 | 38.59 | 45.12 | 43.85 | 39.86 | -0.0815 | 0.2030 | 85.0% | +63.7% | 80.7 | $12.31 |

## Track B — Agent / Harness

| Rank | System | Category | Method Type | Regime Index (±95% CI) | Floor | Crypto | Tokenized Stocks | 4h | 24h | BSS | ECE | CF Pass | Econ DD Red | Coherence | $/1k |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Open Hybrid Harness (Claude Sonnet 5.5)** ★ | Agent / Harness | `Open Agent Harness` | **56.44** ±4.2† | 54.14 | 57.04 | 55.83 | 58.06 | 54.81 | +0.0644 | 0.0617 | 94.0% | +62.6% | 49.5 | $11.02 |
| 2 | **Open Hybrid Harness (Codex GPT-6 Luna)** | Agent / Harness | `Open Agent Harness` | **54.54** ±5.4 | 51.74 | 55.51 | 53.57 | 56.61 | 52.46 | +0.0454 | 0.0972 | 82.0% | +62.6% | 49.0 | $13.97 |
| 3 | **Open Starter Harness (2-Stage Reference)** ★ | Agent / Harness | `Open Agent Harness` | **52.53** ±5.7 | 49.04 | 53.35 | 51.72 | 55.52 | 49.54 | +0.0253 | 0.1204 | 84.0% | +68.7% | 52.4 | $0.00 |

## Horizon Best-Fit Strategy & Model Tier Guide

| Horizon | Scenario Focus | Latency SLA (p95) | Recommended Model Tier | Best-Fit Strategies |
|---|---|---:|---|---|
| `4h` | 4h Tactical Rebalancing | `<= 10000 ms` | Hybrid Causal Stat Anchor + 4-Persona Agent Harness | 4h systematic CTA / momentum vs mean-reversion meta-allocator; US pre-open 08:30 ET macro print & session-handoff risk governor; Cross-track perp funding & basis rebalancing |
| `24h` | 24h Daily Carry & Portfolio Risk | `<= 15000 ms` | Causal Walk-Forward ML + Macro Event Risk Overlay | Daily portfolio VaR / gross-exposure targeting & drawdown governor; Multi-session carry, funding-rate arbitrage, and DVOL hedging; Weekend & macro-event capital preservation gating |

_★ marks non-dominated entries on the Skill / Cost / Latency Pareto frontier within their category._  
_† marks mean 95% block-bootstrap lower CI bound > 50.00 (`block_len=6`, `n_boot=1,000` vs. Session Climatology)._
