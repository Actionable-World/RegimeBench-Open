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
pretty_name: RegimeBench-Open (Replay-v1 & Replay-Micro-v1)
size_categories:
  - 1K<n<10K
configs:
  - config_name: replay-v1
    data_files:
      - split: train
        path: data/replay-v1/train.parquet
      - split: test
        path: data/replay-v1/test.parquet
  - config_name: replay-micro-v1
    data_files:
      - split: train
        path: data/replay-micro-v1/train.parquet
      - split: test
        path: data/replay-micro-v1/test.parquet
---

# RegimeBench-Open (`Replay-v1`) Dataset Card

**Creators:** Thomas & Sean (`Actionable-World`)  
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

### `Replay-Micro-v1` (`5m` · `30m` · `1h`)
Sub-hour suite built from real `1m` (`5m` horizon) and `5m` (`30m` / `1h` horizons) Hyperliquid bars enriched with 6 scale-free microstructure signals (`ofi_proxy_z`, `parkinson_vol_ratio`, `amihud_illiq_z`, `micro_jump_rate`, `spread_proxy_bps`, `toxicity_score`), SHA-256 `ff9916548cb92ef2...`:
- **`train` split:** `2,846` windows across 6 slices.
- **`test` split:** `1,200` OOS windows (`240` per track on `5m` and `30m`, `120` per track on `1h`).
- **Counterfactual Suite:** `150` controlled shock probes (`25` per slice).

### Verified Headline Benchmarks
- **`Replay-v1` (`4h` / `24h`):** Public `#1` **`Open Hybrid Harness (Claude Sonnet 5.5)`** (`56.44 ±4.2` Index, `0.0617` ECE, `94.0%` CF Pass) outperforms `Walk-Forward GBDT (HistGBM)` (`55.33`, `0.0646` ECE, `23.0%` CF Pass) and bare `Claude Sonnet 5.5 (Fair-Prompt)` (`51.19`). Cross-lab verification with **`Open Hybrid Harness (Codex GPT-6 Luna)`** lifts Codex by **`+12.69` Index** (`41.85 -> 54.54 ±5.4`, `Floor 51.74`, `0.0972` ECE, `82.0%` CF Pass).
- **`Replay-Micro-v1` (`5m` / `30m` / `1h`):** Public `#1` **`Open Hybrid Micro Harness (Stat Core + Claude 1h)`** (`60.23 ±6.7` Index, `p95 2654.57ms <= 5s`, `Micro Ready 78.2` at `$2.44/1k`) and **`Open Hybrid Micro Harness (Stat Core + Codex 1h)`** (`58.54 ±7.3` Index, `p95 5606.06ms`, `Micro Ready 72.9` at `$2.22/1k`) outperform `Open Starter Harness` (`57.60`), `Walk-Forward GBDT` (`54.63`), and bare `Claude Sonnet 5.5` (`52.67` at `$8.40/1k`).
- **Live Track Expansion (`v0.3.1`):** Automated `RegimeBench-Live` commits cover `commodities-fx` (`xyz:GOLD`, `xyz:SILVER`, `xyz:CL`, `xyz:JPY`, `xyz:EUR`) alongside `crypto-24x7` and `tokenized-stocks`, settling closed `1h`, `4h`, and `24h` horizons (`33/33` windows settled cleanly).

```python
from datasets import load_dataset

ds_swing = load_dataset("Actionable-World/RegimeBench-Open", "replay-v1")
ds_micro = load_dataset("Actionable-World/RegimeBench-Open", "replay-micro-v1")
```

## Anti-Contamination Guarantees

Every window in `train.parquet`, `test.parquet`, and `counterfactuals.json`:
1. Shifts all timestamps to synthetic epoch `2000-01-01T00:00:00Z`.
2. Removes raw price levels while keeping scale-free relative metrics (`_z`, `_bps`, `_ratio`, `_ret`).
3. Replaces ticker names, venue identifiers, and calendar/macro entity strings with canonical tokens and passes automated `audit_no_leakage()` with zero violations.

## Citation

```bibtex
@software{thomas_sean_2026_regimebench_open,
  title   = {RegimeBench-Open: A Contamination-Resistant Benchmark for Probabilistic Market Regime Forecasting Across Crypto and Tokenized Equities},
  author  = {Thomas and Sean},
  year    = {2026},
  url     = {https://github.com/Actionable-World/RegimeBench-Open},
  license = {CC-BY-4.0}
}
```
