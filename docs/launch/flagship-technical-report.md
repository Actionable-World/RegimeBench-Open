# RegimeBench-Open: A Contamination-Resistant Benchmark for Probabilistic Market Regime Forecasting Across Crypto and Tokenized Equities

**Authors:** wenqingyu, Sean (Actionable-World)  
**Version:** v0.1 (`Replay-v1` + `Live-Commit`)  
**Repository:** `Actionable-World/RegimeBench-Open`  
**Licenses:** Apache-2.0 (Code) · CC-BY-4.0 (Datasets & Ledgers)

---

## Executive Summary

Most public financial AI benchmarks fall into one of two failure modes: static multiple-choice/QA suites easily memorized from pre-training corpora, or short-horizon leveraged PnL arenas dominated by return variance rather than forecasting skill. **RegimeBench-Open** addresses both failure modes by evaluating probabilistic **5-state forward market-regime forecasting** (`regime-tax-v2`) across **24/7 crypto perpetuals** and **24/7 on-chain tokenized US stocks (Hyperliquid HIP-3)** over dual horizons (**`4h`** tactical and **`24h`** multi-session carry).

Our verified `Replay-v1` benchmark (`960` held-out out-of-sample test windows + `100` causal counterfactual stress probes derived from `205` days of continuous Hyperliquid and Deribit data from `2026-05-16` to `2026-12-07`) demonstrates four core findings:

1. **Market-Structure Stratification Matters (`+4.83` Index Gap):** A strictly past-only **Session Climatology** baseline (`Index = 50.00`) beats **Global Climatology** (`Index = 47.52`) primarily on **`tokenized-stocks`** (`50.00` vs. `45.17`), whereas **`crypto-24x7`** shows near-identical unconditional priors (`50.00` vs. `49.86`). Pooling crypto and tokenized equities under a single unstratified score obscures real structural differences.
2. **Tabular ML Beats Unassisted Heuristics on Calibration — But Fails Causal Stress Tests:** **Walk-Forward GBDT (HistGBM)** (`Non-LLM Algorithm`) leads the `Replay-v1` table at **`55.33` Regime Index** (`BSS = +0.0533`, `Floor = 53.07`, best `ECE = 0.0646`, `$0.00/1k`), beating `Session Climatology` across every track and horizon (`Crypto 55.77`, `Tokenized Stocks 54.89`, `4h 56.23`, `24h 54.44`). Yet it scores only **`23.0%`** on the **`RegimeBench-CF`** counterfactual monotonicity suite because decision-tree leaf boundaries saturate outside training support.
3. **Open Agent Scaffolds Show Strong Causal Sensitivity & Risk Control:** Our transparent 2-stage **Open Starter Harness** (`Open Agent Harness`) achieves **`52.53` Regime Index** (`BSS = +0.0253`) while reaching **`84.0%` CF Pass** and **`+68.7%` zero-parameter drawdown reduction**.
4. **Frontier `Fair-Prompt LLM` Runs Reveal a Sharp Calibration-vs-Physics Divide:** Evaluated via isolated non-overlapping batches (`Claude Code CLI`), **Claude Sonnet 5.5 (Fair-Prompt)** scores **`51.19` Regime Index** (`Floor = 46.83`, `Crypto 51.69`, `Stocks 50.70`, `4h 54.25`, `24h 48.14`, `BSS = +0.0119`, `$7.94/1k`, `p50 = 2058.45ms`), outperforming `Session Climatology` (`50.00`) and posting leaderboard-best **Economic DD Reduction (`+71.3%`)** and **Horizon Coherence (`82.1`)** plus **`80.0%` CF Pass**. By contrast, **Claude Opus 5.5 (Fair-Prompt)** shows strong causal sensitivity (**`79.0%` CF Pass**, `81.6` Coherence, `+68.5%` DD Red) yet drops to **`47.84` Regime Index** (`BSS = -0.0216`, `$16.25/1k`, `p50 = 2895.70ms`) due to higher calibration error (`ECE = 0.1444` vs. `0.1181`) and over-confident `24h` (`44.39`) calls. Larger model scale alone does not replace explicit probabilistic calibration or agent/harness critique.

---

## 1. Benchmark Architecture & Dual-Mode Contamination Immunity

- **`Replay-v1` (`Replay-DeID`):** `4,344` sealed historical windows (`3,384` train / `960` held-out OOS test across `4` slices of `240` windows each) separated by a strict **24-hour chronological purge gap** (`6` four-hour steps) so overlapping `24h` targets cannot leak into test. Every packet shifts timestamps to `2000-01-01T00:00:00Z`, removes raw prices (`close`, `mark`, `spot`, `vwap`), anonymizes tickers/venues/macro names, and passes programmatic `audit_no_leakage`.
- **`RegimeBench-Live` (`Live-Commit`):** Scheduled GitHub Actions workflows snapshot unresolved 4h/24h packets at `00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC`, accept SHA-256 forecast commitments prior to close (`as_of_utc + 15m`), and deterministically settle forward physics against pre-frozen causal quantiles once the window closes.

---

## 2. Verified `Replay-v1` Baseline Results (`dataset_sha256: e96380c904846b18...`)

| Rank | System | Division | Method Type | Regime Index | Floor | Crypto | Tokenized Stocks | 4h | 24h | BSS | ECE ↓ | CF Pass | Econ DD Red | Coherence | $/1k |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Walk-Forward GBDT (HistGBM)** ★ | Models & ML | `Non-LLM Algorithm` | **55.33** | 53.07 | 55.77 | 54.89 | 56.23 | 54.44 | +0.0533 | 0.0646 | 23.0% | +57.2% | 49.1 | $0.00 |
| 2 | **EWMA-Markov Filter** ★ | Models & ML | `Non-LLM Baseline` | **53.90** | 50.82 | 54.14 | 53.67 | 56.43 | 51.37 | +0.0390 | 0.1036 | 67.0% | +70.1% | 71.4 | $0.00 |
| 3 | **Open Starter Harness (2-Stage)** ★ | Agent / Harness | `Open Agent Harness` | **52.53** | 49.04 | 53.35 | 51.72 | 55.52 | 49.54 | +0.0253 | 0.1204 | 84.0% | +68.7% | 52.4 | $0.00 |
| 4 | **Claude Sonnet 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **51.19** | 46.83 | 51.69 | 50.70 | 54.25 | 48.14 | +0.0119 | 0.1181 | 80.0% | +71.3% | 82.1 | $7.94 |
| 5 | **Session Climatology (Anchor)** | Models & ML | `Non-LLM Baseline` | **50.00** | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | +0.0000 | 0.1218 | 6.0% | +60.8% | 50.0 | $0.00 |
| 6 | **Claude Opus 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **47.84** | 43.44 | 47.11 | 48.57 | 51.29 | 44.39 | -0.0216 | 0.1444 | 79.0% | +68.5% | 81.6 | $16.25 |
| 7 | **Global Climatology (Past-Only)** | Models & ML | `Non-LLM Baseline` | **47.52** | 42.98 | 49.86 | 45.17 | 46.35 | 48.68 | -0.0248 | 0.1092 | 0.0% | +63.4% | 48.8 | $0.00 |

### Frontier & Open-Weights Evaluation Status
- `Fair-Prompt LLM` (**Verified**): `Claude Sonnet 5.5` (`51.19`, `$7.94/1k`, `p50=2058.45ms`) and `Claude Opus 5.5` (`47.84`, `$16.25/1k`, `p50=2895.70ms`) evaluated across all `1,060` items (`960` OOS + `100` CF, `100.0%` Gate A). Additional frontier models (`Codex`, `Gemini`, `GPT`, `DeepSeek`, `Qwen`) can be added via `scripts/run_frontier_cli_baselines.sh` or `scripts/run_frontier_baselines.sh`.
- `Zero-Shot Model` & `Fine-Tuned / Distilled Model`: Open for community runs via `regimebench eval --prompt-mode zero-shot` and community PRs under `submissions/community/`.

---

## 3. Reproducibility & Open Governance

All code (`Apache-2.0`), sealed datasets & Parquet splits (`CC-BY-4.0`), submission verification (`regimebench verify`), and static leaderboard artifacts live in `Actionable-World/RegimeBench-Open`. Proprietary trading strategies and private multi-agent harnesses are intentionally kept in separate repositories under strict governance boundaries so the public benchmark remains neutral, keyless, and independently auditable.
