# Launch Thread Draft — X / Twitter (`RegimeBench-Open`)

**Authors:** wenqingyu, Sean (Actionable-World)

---

**1/**
Most financial LLM benchmarks test either static textbook QA (memorized) or 30-day trading PnL (95% price noise & leverage luck).

Today we're introducing **RegimeBench-Open** — an open-source, contamination-resistant benchmark for probabilistic **market regime forecasting** across **24/7 Crypto** and **Tokenized US Stocks (HIP-3)** over `4h` & `24h` horizons. 🧵👇

**2/**
Why market regimes instead of "up or down in 4h"?
Directional 4h price moves are near white noise. What real trading desks actually rely on is structural regime physics:
- `STRESS_LIQUIDITY` (vol spikes / jumps)
- `QUIET_ILLIQUID` (sub-cost chop)
- `DISPERSION_IDIO` (decoupled stock-picking)
- `TREND_ORDERLY` (persistent directional flow)
- `RANGE_ACTIVE` (active two-way range)

All labeled deterministically from past-only quantiles (`regime-tax-v2`). Zero LLM-as-judge. Zero hand labels.

**3/**
How we eliminate benchmark contamination (`Replay-DeID` + `Live-Commit`):
1️⃣ **Replay-v1 (960 OOS windows + 100 counterfactual probes):** Dates shifted to `2000-01-01`, raw prices stripped, tickers/venues/macro names scrubbed (`BTC → CRYPTO_ASSET_01`, `xyz:NVDA → EQUITY_ASSET_04`), plus a strict 24h train/test purge gap.
2️⃣ **Live-Commit:** Automated SHA-256 commit-before-close every 4h on GitHub Actions, settled deterministically once horizons expire.

**4/**
Why separating **Crypto 24/7** from **Tokenized US Stocks 24/7** was non-negotiable:
In `Replay-v1` (May–Dec 2026 real Hyperliquid + Deribit feeds):
- Simple Session Climatology beats Global Climatology by **+4.83 Regime Index points on Tokenized Stocks** (`50.00` vs `45.17`) vs only **+0.14 on Crypto** (`50.00` vs `49.86`).
Pooling them into one score hides structural blind spots!

**5/**
Our anti-strawman rule: put real Quant/ML models right on the main leaderboard with explicit method-type badges (`Non-LLM Algorithm`, `Non-LLM Baseline`, `Zero-Shot Model`, `Fair-Prompt LLM`, `Open Agent Harness`, `Proprietary Harness`) and separate **Models & ML** from **Agent / Harness** divisions.

**6/**
Verified `Replay-v1` scoreboard (`50.00` = Session Climatology, all `1,060` windows & CF probes):
🥇 `Walk-Forward GBDT` [`Non-LLM Algorithm`]: **55.33 Index** (`BSS +0.0533`, `ECE 0.0646`) — **but only 23.0% on Counterfactual Stress Tests!**
🥈 `EWMA-Markov Filter` [`Non-LLM Baseline`]: **53.90 Index** (`67.0%` CF, `+70.1%` DD reduction)
🥉 `Open Starter Harness` [`Open Agent Harness`]: **52.53 Index** (`84.0%` CF, `+68.7%` DD reduction)
4️⃣ `Claude Sonnet 5.5` [`Fair-Prompt LLM`]: **51.19 Index** (`80.0%` CF, top **`+71.3%` DD reduction** & **82.1 Coherence**, `$7.94/1k`)
6️⃣ `Claude Opus 5.5` [`Fair-Prompt LLM`]: **47.84 Index** (`79.0%` CF, `ECE 0.1444`, `$16.25/1k`)

Look at that surprise: single-pass Frontier LLMs nail counterfactual stress (`79–80%` CF) & horizon coherence (`82.1`), yet still trail regularized GBDT on raw Brier calibration — and Sonnet 5.5 beats flagship Opus 5.5 by `+3.35` Index at half the cost!

**7/**
Every entry is scored across 6 pillars:
- 0–100 Regime Index + Worst-Track Floor (`min` slice score)
- Murphy Reliability/Resolution & Top-1 ECE
- `RegimeBench-CF` Counterfactual Stress Probes
- Zero-Parameter Economic Utility (DD reduction & stress tail-loss avoidance net of fees)
- `4h` vs `24h` Horizon Coherence
- Cost (`$/1k windows`) & `p50` Latency Pareto frontier

**8/**
Try your own model, authenticated CLI, or Python agent in 3 commands (Apache-2.0 code · CC-BY-4.0 datasets):
```bash
uv tool install regimebench
regimebench eval --dataset datasets/replay-v1 --submission-id my_model \
  --adapter claude-cli --model sonnet --prompt-mode fair --batch-size 10 \
  --out submissions/community/my_model
regimebench verify submissions/community/my_model
```
(Also supports `openrouter`, `openai`, `anthropic`, `ollama`, and `codex-cli`.) Built by **wenqingyu** & **Sean** (`Actionable-World/RegimeBench-Open`). PRs & frontier runs welcome! 🚀
