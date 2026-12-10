# Show HN / Reddit Announcement Draft (`r/MachineLearning`, `r/algotrading`, `Show HN`)

**Authors:** Thomas & Sean (Actionable-World)

---

### Title Options
- **Show HN:** Why GPT-6 scores 85% on market stress tests yet loses to a 1990s Markov filter on Brier score (RegimeBench-Open)
- **`r/algotrading` / `r/MachineLearning`:** We built RegimeBench-Open & RegimeBench-Micro — an open, commit-before-close benchmark for 5-state market regime forecasting (`5m`/`30m`/`1h`/`4h`/`24h`) across 24/7 Crypto + Hyperliquid HIP-3 Stocks

---

### Post Body

Hey everyone — **Thomas & Sean** here. Why does a frontier model score **85.0%** on causal market shock sensitivity yet finish at **41.85 Regime Index** — far behind **Walk-Forward GBDT (`55.33`)** and an **EWMA-Markov filter (`53.90`)**? That **Calibration Paradox** is the central empirical finding of **RegimeBench-Open** (`Actionable-World/RegimeBench-Open`, Apache-2.0 code, CC-BY-4.0 datasets), an open-source evaluation suite inspired by `LiveBench` and `ForecastBench` for **probabilistic market regime forecasting** across **24/7 crypto (`BTC/ETH/SOL`)** and **24/7 on-chain tokenized US equities (`HIP-3 xyz:XYZ100, NVDA, TSLA, AAPL, META, AMZN`)**.

#### Why we built it
1. **Short-horizon PnL contests are mostly luck; static finance benchmarks are contaminated.** Instead of predicting noisy 4h candle direction, systems predict calibrated probability distributions over 5 deterministic forward market-physics states (`STRESS_LIQUIDITY`, `QUIET_ILLIQUID`, `DISPERSION_IDIO`, `TREND_ORDERLY`, `RANGE_ACTIVE`) across core swing horizons (**`4h`**, **`24h`**) and intraday **`RegimeBench-Micro`** execution horizons (**`5m`**, **`30m`**, **`1h`** with strict latency SLAs).
2. **Crypto vs. Tokenized US Stocks have completely different physics.** Even when both trade 24/7 on-chain, tokenized US stocks still cluster strongly around 08:30 ET macro releases, RTH opens, and weekend/holiday underlying closures (we also audit `6/10/18 bps` session-tiered HIP-3 friction alongside flat fees). A simple past-only **Session Climatology** (`50.00` anchor) gains **+4.83 Regime Index** over Global Climatology on Tokenized Stocks (`45.17`), vs `+0.14` on Crypto (`49.86`).
3. **No strawman baselines & strict Method-Type labeling.** Too many LLM finance papers compare a prompted agent against random/buy-and-hold baselines. Every submission declares an explicit type (`Non-LLM Baseline`, `Non-LLM Algorithm`, `Zero-Shot Model`, `Fair-Prompt LLM`, `Fine-Tuned / Distilled Model`, `Open Agent Harness`, `Proprietary Harness`) and sits directly beside strictly causal **Walk-Forward GBDT (HistGBM)** (`55.33 ±2.8` Index, `0.0646` ECE) and **EWMA-Markov** (`53.90 ±5.4` Index) — plus `Hawkes Intensity & OFI` (`59.18` on `Replay-Micro-v1`).

#### What makes the evaluation hard to game & early Frontier findings
- **`Replay-v1` (De-Identified OOS):** `960` test windows + `100` counterfactual probes (`205` days of keyless public Hyperliquid + Deribit data). Timestamps shifted to `2000-01-01`, raw prices removed, entities scrubbed (`BTC -> CRYPTO_ASSET_01`, `FOMC -> CENTRAL_BANK_ALPHA`), 24h train/test purge gap enforced, verified by programmatic leakage audits.
- **`RegimeBench-CF` Counterfactual Stress Suite & Solving the Calibration Paradox Cross-Lab:** Our best tabular baseline (**`Walk-Forward GBDT`**, `55.33 ±3.1` Index, `0.0646` ECE) passes only **23.0%** of controlled perturbation probes, whereas bare Frontier LLMs hit **79–85% CF Pass** yet trail on Brier calibration (`Codex GPT-6 Luna` `41.85` at `ECE 0.2030`, `Claude Opus 5.5` `47.84`, `Claude Sonnet 5.5 Fair` `51.19` with `+71.3%` DD reduction and `82.1` Coherence). Pairing causal statistical priors (`GBDT` + `EWMA-Markov`) with Stage-2 residual reasoning in our public **`Open Hybrid Harness`** solves both sides across both labs — lifting **`Claude Sonnet 5.5`** to **56.44 ±4.2 Index (#1)** (`0.0617` ECE, `94.0%` CF Pass) and **`Codex GPT-6 Luna`** by **`+12.69` Index** (`41.85 -> 54.54 ±5.4`, **#3**, `0.0972` ECE, `82.0%` CF Pass). And on intraday `Replay-Micro-v1` (`5m`/`30m`/`1h`), routing `5m`/`30m` through the sub-ms statistical core while reserving frontier reasoning for `1h` lifts **`Open Hybrid Micro Harness`** to **60.23 ±6.7 Index (#1, Claude `1h`)** and **58.54 ±7.3 Index (#4, Codex `1h`)** (vs bare `Claude Sonnet 5.5` at `52.67` / `Micro Ready 54.5`).
- **Interactive Portal & Live Ledger:** Live leaderboard, 5-axis comparisons, 10-bin calibration curves, and research blog at `https://actionable-world.github.io/RegimeBench-Open/` with automated 4h GitHub Actions `Live-Commit` settlements.
- **`RegimeBench-Live`:** Automated 4h GitHub Actions snapshot & deterministic post-horizon settlement using SHA-256 commit-before-close ledgers.
- **Zero-Parameter Economic Utility Overlay & Pareto Frontier:** Measures fee-adjusted drawdown reduction, stress tail-loss avoidance, `4h` vs `24h` coherence, and `$/1k windows` vs `p50` latency.

Would love feedback from both ML benchmark folks and quant researchers — especially if you run your favorite open-weights or frontier models via `regimebench eval` and open a PR under `submissions/community/`!
