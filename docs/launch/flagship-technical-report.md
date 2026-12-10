# RegimeBench-Open: A Contamination-Resistant Benchmark for Probabilistic Market Regime Forecasting Across Crypto and Tokenized Equities

**Authors:** Thomas & Sean (Actionable-World)  
**Version:** v0.1 (`Replay-v1` + `Live-Commit`)  
**Repository:** `Actionable-World/RegimeBench-Open`  
**Portal:** `https://actionable-world.github.io/RegimeBench-Open/` · **Licenses:** Apache-2.0 (Code) · CC-BY-4.0 (Datasets & Ledgers)

---

## Executive Summary

Most public financial AI benchmarks fall into one of two failure modes: static multiple-choice/QA suites easily memorized from pre-training corpora, or short-horizon leveraged PnL arenas dominated by return variance rather than forecasting skill. **RegimeBench-Open** addresses both failure modes by evaluating probabilistic **5-state forward market-regime forecasting** (`regime-tax-v2`) across **24/7 crypto perpetuals** and **24/7 on-chain tokenized US stocks (Hyperliquid HIP-3)** over dual horizons (**`4h`** tactical and **`24h`** multi-session carry).

Our verified `Replay-v1` benchmark (`960` held-out out-of-sample test windows + `100` causal counterfactual stress probes derived from `205` days of continuous Hyperliquid and Deribit data from `2026-05-16` to `2026-12-07`) demonstrates four core findings:

1. **Market-Structure Stratification Matters (`+4.83` Index Gap):** A strictly past-only **Session Climatology** baseline (`Index = 50.00`) beats **Global Climatology** (`Index = 47.52`) primarily on **`tokenized-stocks`** (`50.00` vs. `45.17`), whereas **`crypto-24x7`** shows near-identical unconditional priors (`50.00` vs. `49.86`). Pooling crypto and tokenized equities under a single unstratified score obscures real structural differences.
2. **Tabular ML Beats Unassisted Heuristics on Calibration — But Fails Causal Stress Tests:** **Walk-Forward GBDT (HistGBM)** (`Non-LLM Algorithm`) leads the `Replay-v1` table at **`55.33` Regime Index** (`BSS = +0.0533`, `Floor = 53.07`, best `ECE = 0.0646`, `$0.00/1k`), beating `Session Climatology` across every track and horizon (`Crypto 55.77`, `Tokenized Stocks 54.89`, `4h 56.23`, `24h 54.44`). Yet it scores only **`23.0%`** on the **`RegimeBench-CF`** counterfactual monotonicity suite because decision-tree leaf boundaries saturate outside training support.
3. **Open Agent & Hybrid Scaffolds Solve the Calibration Paradox Cross-Lab:** Our transparent **Open Starter Harness** achieves **`52.53 ±5.7` Regime Index** (`84.0%` CF Pass). Pairing walk-forward statistical priors (`GBDT` + `EWMA-Markov`) with bounded Stage-2 LLM reasoning in our public **`Open Hybrid Harness`** (`--prompt-mode hybrid-harness`) breaks both classical ML (`23.0%` CF) and raw LLM (`ECE 0.118–0.203`) ceilings across both labs: **`Open Hybrid Harness (Claude Sonnet 5.5)`** leads the `Replay-v1` table at **`56.44 ±4.2†` Index** (`0.0617` ECE, `94.0%` CF Pass), and **`Open Hybrid Harness (Codex GPT-6 Luna)`** surges **`+12.69` Index** over bare Codex to **`54.54 ±5.4` (#3)** (`Floor 51.74`, `0.0972` ECE, `82.0%` CF Pass).
4. **Cross-Lab `Fair-Prompt LLM` Runs Expose a Calibration-vs-Physics Divide:** Evaluated via isolated non-overlapping batches (`Claude Code CLI` & `Codex CLI`), **Claude Sonnet 5.5** scores **`51.19` Regime Index** (`$7.94/1k`, `p50=2058.45ms`), topping `Session Climatology` (`50.00`) and posting leaderboard-best **`+71.3%` Econ DD Reduction** & **`82.1` Horizon Coherence** with **`80.0%` CF Pass**. **Claude Opus 5.5** slips to **`47.84`** (`79.0%` CF Pass, `ECE 0.1444`, `$16.25/1k`), while OpenAI's **Codex GPT-6 Luna** achieves leaderboard-best bare **`85.0%` CF Pass** (`80.7` Coherence, `+63.7%` DD Red, `$12.31/1k`, `p50=5215.51ms`) yet finishes at **`41.85` Index** (`Crypto 38.59`, `Stocks 45.12`) due to heavy probability overconfidence (`ECE 0.2030`) until paired with causal priors in the Hybrid Harness (`54.54`).

---

## 1. Benchmark Architecture & Dual-Mode Contamination Immunity

- **`Replay-v1` (`Replay-DeID`):** `4,344` sealed historical windows (`3,384` train / `960` held-out OOS test across `4` slices of `240` windows each) separated by a strict **24-hour chronological purge gap** (`6` four-hour steps) so overlapping `24h` targets cannot leak into test. Every packet shifts timestamps to `2000-01-01T00:00:00Z`, removes raw prices (`close`, `mark`, `spot`, `vwap`), anonymizes tickers/venues/macro names, and passes programmatic `audit_no_leakage`.
- **`RegimeBench-Live` (`Live-Commit`):** Scheduled GitHub Actions workflows snapshot unresolved 4h/24h packets at `00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC`, accept SHA-256 forecast commitments prior to close (`as_of_utc + 15m`), and deterministically settle forward physics against pre-frozen causal quantiles once the window closes.

---

## 2. Verified `Replay-v1` Baseline Results (`dataset_sha256: e96380c904846b18...`)

| Rank | System | Division | Method Type | Regime Index (±95% CI) | Floor | Crypto | Tokenized Stocks | 4h | 24h | BSS | ECE ↓ | CF Pass | Econ DD Red | Coherence | $/1k |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Open Hybrid Harness (Claude Sonnet 5.5)** ★ | Agent / Harness | `Open Agent Harness` | **56.44** ±4.2† | 54.14 | 57.04 | 55.83 | 58.06 | 54.81 | +0.0644 | 0.0617 | 94.0% | +62.6% | 49.5 | $11.02 |
| 2 | **Walk-Forward GBDT (HistGBM)** ★ | Models & ML | `Non-LLM Algorithm` | **55.33** ±3.1† | 53.07 | 55.77 | 54.89 | 56.23 | 54.44 | +0.0533 | 0.0646 | 23.0% | +57.2% | 49.1 | $0.00 |
| 3 | **Open Hybrid Harness (Codex GPT-6 Luna)** | Agent / Harness | `Open Agent Harness` | **54.54** ±5.4 | 51.74 | 55.51 | 53.57 | 56.61 | 52.46 | +0.0454 | 0.0972 | 82.0% | +62.6% | 49.0 | $13.97 |
| 4 | **EWMA-Markov Filter** ★ | Models & ML | `Non-LLM Baseline` | **53.90** ±5.7 | 50.82 | 54.14 | 53.67 | 56.43 | 51.37 | +0.0390 | 0.1036 | 67.0% | +70.1% | 71.4 | $0.00 |
| 5 | **Open Starter Harness (2-Stage)** ★ | Agent / Harness | `Open Agent Harness` | **52.53** ±5.7 | 49.04 | 53.35 | 51.72 | 55.52 | 49.54 | +0.0253 | 0.1204 | 84.0% | +68.7% | 52.4 | $0.00 |
| 6 | **Claude Sonnet 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **51.19** ±10.1 | 46.83 | 51.69 | 50.70 | 54.25 | 48.14 | +0.0119 | 0.1181 | 80.0% | +71.3% | 82.1 | $7.94 |
| 7 | **Claude Sonnet 5.5 (Zero-Shot)** | Models & ML | `Zero-Shot Model` | **50.05** ±10.0 | 45.32 | 51.93 | 48.18 | 53.62 | 46.48 | +0.0005 | 0.1191 | 74.0% | +76.5% | 81.7 | $7.92 |
| 8 | **Session Climatology (Anchor)** | Models & ML | `Non-LLM Baseline` | **50.00** ±0.0 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | +0.0000 | 0.1218 | 6.0% | +60.8% | 50.0 | $0.00 |
| 9 | **Claude Opus 5.5 (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **47.84** ±11.1 | 43.44 | 47.11 | 48.57 | 51.29 | 44.39 | -0.0216 | 0.1444 | 79.0% | +68.5% | 81.6 | $16.25 |
| 10 | **Global Climatology (Past-Only)** | Models & ML | `Non-LLM Baseline` | **47.52** ±4.4 | 42.98 | 49.86 | 45.17 | 46.35 | 48.68 | -0.0248 | 0.1092 | 0.0% | +63.4% | 48.8 | $0.00 |
| 11 | **Codex GPT-6 Luna (Fair-Prompt)** | Models & ML | `Fair-Prompt LLM` | **41.85** ±11.4 | 37.74 | 38.59 | 45.12 | 43.85 | 39.86 | -0.0815 | 0.2030 | 85.0% | +63.7% | 80.7 | $12.31 |

### Frontier & Open-Weights Evaluation Status
- `Open Agent Harness` (**Verified Cross-Lab Hybrid**): `Open Hybrid Harness (Claude Sonnet 5.5)` (**`56.44 ±4.2†`**, `0.0617` ECE, **`94.0%` CF**, `$11.02/1k`) and `Open Hybrid Harness (Codex GPT-6 Luna)` (**`54.54 ±5.4`**, `Floor 51.74`, `0.0972` ECE, `82.0%` CF, `$13.97/1k`).
- `Fair-Prompt LLM` (**Verified Cross-Lab**): `Claude Sonnet 5.5` (`51.19`, `80.0%` CF, `$7.94/1k`, `p50=2058.45ms`), `Claude Opus 5.5` (`47.84`, `79.0%` CF, `$16.25/1k`, `p50=2895.70ms`), and `Codex GPT-6 Luna` (`41.85`, bare `85.0%` CF, `ECE 0.2030`, `$12.31/1k`, `p50=5215.51ms`) across all `1,060` items.
- `Zero-Shot Model` & `Fine-Tuned / Distilled Model`: Open via `regimebench eval --prompt-mode raw --method-type zero_shot_model` and community PRs under `submissions/community/`.

---

## 3. Reproducibility & Open Governance

All code (`Apache-2.0`), sealed datasets & Parquet splits (`CC-BY-4.0`), submission verification (`regimebench verify`), and static leaderboard artifacts live in `Actionable-World/RegimeBench-Open`. Proprietary trading strategies and private multi-agent harnesses are intentionally kept in separate repositories under strict governance boundaries so the public benchmark remains neutral, keyless, and independently auditable.
