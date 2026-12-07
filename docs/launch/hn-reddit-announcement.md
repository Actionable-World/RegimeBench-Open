# Show HN / Reddit Announcement Draft (`r/MachineLearning`, `r/algotrading`, `Show HN`)

**Authors:** Thomas & Sean (Actionable-World)

---

### Title Options
- **Show HN:** RegimeBench-Open – Contamination-free benchmark for crypto and tokenized stock regime forecasting
- **`r/algotrading` / `r/MachineLearning`:** We built an open, commit-before-close benchmark for 5-state market regime forecasting (24/7 Crypto + Tokenized US Stocks) with Walk-Forward GBDT & Counterfactual Stress Probes

---

### Post Body

Hey everyone — **Thomas & Sean** here. We just put together **RegimeBench-Open** (`Actionable-World/RegimeBench-Open`, Apache-2.0 code, CC-BY-4.0 datasets), an open-source evaluation suite inspired by `LiveBench` and `ForecastBench` but tailored specifically for **probabilistic market regime forecasting** across **24/7 crypto (`BTC/ETH/SOL`)** and **24/7 on-chain tokenized US equities (`HIP-3 xyz:XYZ100, NVDA, TSLA, AAPL, META, AMZN`)**.

#### Why we built it
1. **Short-horizon PnL contests are mostly luck; static finance benchmarks are contaminated.** Instead of predicting noisy 4h candle direction, systems predict calibrated probability distributions over 5 deterministic forward market-physics states (`STRESS_LIQUIDITY`, `QUIET_ILLIQUID`, `DISPERSION_IDIO`, `TREND_ORDERLY`, `RANGE_ACTIVE`) across both **4h** and **24h** horizons, plus transition hazard and epistemic uncertainty.
2. **Crypto vs. Tokenized US Stocks have completely different physics.** Even when both trade 24/7 on-chain, tokenized US stocks still cluster strongly around 08:30 ET macro releases, RTH opens, and weekend/holiday underlying closures. A simple past-only **Session Climatology** (`50.00` anchor) gains **+4.83 Regime Index** over Global Climatology on Tokenized Stocks (`45.17`), vs `+0.14` on Crypto (`49.86`).
3. **No strawman baselines & strict Method-Type labeling.** Too many LLM finance papers compare a prompted agent against random/buy-and-hold baselines. Every submission here declares an explicit type (`Non-LLM Baseline`, `Non-LLM Algorithm`, `Zero-Shot Model`, `Fair-Prompt LLM`, `Fine-Tuned / Distilled Model`, `Open Agent Harness`, `Proprietary Harness`) and sits directly beside strictly causal **Walk-Forward GBDT (HistGBM)** (`55.33` Index, `0.0646` ECE) and **EWMA-Markov** (`53.90` Index).

#### What makes the evaluation hard to game & early Frontier findings
- **`Replay-v1` (De-Identified OOS):** `960` test windows + `100` counterfactual probes (`205` days of keyless public Hyperliquid + Deribit data). Timestamps shifted to `2000-01-01`, raw prices removed, entities scrubbed (`BTC -> CRYPTO_ASSET_01`, `FOMC -> CENTRAL_BANK_ALPHA`), 24h train/test purge gap enforced, verified by programmatic leakage audits.
- **`RegimeBench-CF` Counterfactual Stress Suite & Cross-Lab `Fair-Prompt LLM` Contrast:** Our best tabular baseline (**`Walk-Forward GBDT`**, `55.33` Index) passes only **23.0%** of controlled perturbation probes, whereas our deterministic 2-stage **`Open Starter Harness`** hits **84.0% CF Pass** (`52.53` Index). Across Frontier `Fair-Prompt LLM` models, OpenAI's **`Codex GPT-6 Luna`** tops the entire table at **85.0% CF Pass** yet drops to **`41.85` Index** (`ECE 0.2030`, `$12.31/1k`), Anthropic's **`Claude Sonnet 5.5`** reaches **`51.19` Index** (`80.0%` CF Pass, leaderboard-best **`+71.3%` drawdown reduction** and **`82.1` Horizon Coherence**, `$7.94/1k`), and flagship **`Claude Opus 5.5`** scores **`47.84` Index** (`79.0%` CF Pass, `ECE 0.1444`, `$16.25/1k`) — showing frontier models excel at causal shock physics (`79–85%` CF) while losing to regularized GBDT on Brier calibration.
- **Interactive Portal & Live Ledger:** Live leaderboard, 5-axis comparisons, 10-bin calibration curves, and research blog at `https://actionable-world.github.io/RegimeBench-Open/` with automated 4h GitHub Actions `Live-Commit` settlements.
- **`RegimeBench-Live`:** Automated 4h GitHub Actions snapshot & deterministic post-horizon settlement using SHA-256 commit-before-close ledgers.
- **Zero-Parameter Economic Utility Overlay & Pareto Frontier:** Measures fee-adjusted drawdown reduction, stress tail-loss avoidance, `4h` vs `24h` coherence, and `$/1k windows` vs `p50` latency.

Would love feedback from both ML benchmark folks and quant researchers — especially if you run your favorite open-weights or frontier models via `regimebench eval` and open a PR under `submissions/community/`!
