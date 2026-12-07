---
license: cc-by-4.0
task_categories:
  - time-series-forecasting
  - tabular-classification
  - text-classification
tags:
  - finance
  - crypto
  - tokenized-stocks
  - hyperliquid
  - market-regimes
  - calibration
  - brier-score
  - contamination-free
pretty_name: RegimeBench-Open Replay-v1
size_categories:
  - 1K<n<10K
configs:
  - config_name: replay-v1
    data_files:
      - split: train
        path: data/replay-v1/train.parquet
      - split: test
        path: data/replay-v1/test.parquet
---

# RegimeBench-Open (`Replay-v1`) Dataset Card

**Creators:** wenqingyu, Sean (`Actionable-World`)  
**Repository:** https://github.com/Actionable-World/RegimeBench-Open  
**Dataset License:** CC-BY-4.0  
**Code License:** Apache-2.0  

## Dataset Summary

`RegimeBench-Open` (`Replay-v1`, SHA-256: `e96380c904846b18e1abc16f617db037d62484f06e2b86fab876840568f2d56e`) is a zero-leakage, de-identified out-of-sample benchmark for **5-state probabilistic market regime forecasting** (`STRESS_LIQUIDITY`, `QUIET_ILLIQUID`, `DISPERSION_IDIO`, `TREND_ORDERLY`, `RANGE_ACTIVE`) across:

- **`crypto-24x7`:** Hyperliquid native `BTC`, `ETH`, `SOL` + funding history + Deribit hourly DVOL
- **`tokenized-stocks`:** Hyperliquid HIP-3 `xyz:XYZ100`, `xyz:NVDA`, `xyz:TSLA`, `xyz:AAPL`, `xyz:META`, `xyz:AMZN` + funding + `America/New_York` session structure + public FOMC/CPI/NFP schedules

Both tracks are sampled over **`4h`** and **`24h`** horizons (`2026-05-16 .. 2026-12-07` underlying collection range prior to de-identification):
- **`train` split:** `3,384` de-identified point-in-time windows (`846` per `(track, horizon)` slice), separated from test by a strict **24-hour chronological purge gap**.
- **`test` split:** `960` held-out OOS evaluation windows (`240` per `(track, horizon)` slice).
- **Counterfactual Suite (`counterfactuals.json`):** `100` controlled shock perturbation cases (`25` per slice across 5 causal perturbation kinds).

## Anti-Contamination Guarantees

Every window in `train.parquet`, `test.parquet`, and `counterfactuals.json`:
1. Shifts all timestamps to synthetic epoch `2000-01-01T00:00:00Z`.
2. Removes raw price levels while keeping scale-free relative metrics (`_z`, `_bps`, `_ratio`, `_ret`).
3. Replaces ticker names, venue identifiers, and calendar/macro entity strings with canonical tokens and passes automated `audit_no_leakage()` with zero violations.

## Citation

```bibtex
@software{wenqingyu_sean_2026_regimebench_open,
  title   = {RegimeBench-Open: A Contamination-Resistant Benchmark for Probabilistic Market Regime Forecasting Across Crypto and Tokenized Equities},
  author  = {wenqingyu and Sean},
  year    = {2026},
  url     = {https://github.com/Actionable-World/RegimeBench-Open},
  license = {CC-BY-4.0}
}
```
