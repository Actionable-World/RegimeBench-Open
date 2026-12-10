# Methodology Specification (`regime-tax-v2`)

## 1. Why Forward Regime Physics Instead of Short-Horizon Price Prediction?

Single-asset 4-hour return direction in liquid crypto or equity markets exhibits roughly 95%+ noise. Short-horizon trading competitions based solely on 14–30 day PnL routinely reward whichever entrant happened to hold leverage during a single breakout or macro surprise.

**RegimeBench-Open** instead evaluates a model's ability to forecast **structural market physics** across two complementary horizons (`4h` tactical execution and `24h` multi-session risk carry) using five mutually exclusive, deterministically labeled forward states (`regime-tax-v2`):

| Precedence | State | Physical Definition (`(t0, t0 + H]` vs past 180-window quantiles) |
|---|---|---|
| 1 | `STRESS_LIQUIDITY` | `fwd_realized_vol >= Q_0.85` OR `max_hourly_return >= 3.0 * step_sigma_168h` OR liquidity shock |
| 2 | `QUIET_ILLIQUID` | Non-stress AND (`fwd_realized_vol < Q_0.40` OR `fwd_range_bps < 2.0 * round_trip_cost_bps`) |
| 3 | `DISPERSION_IDIO` | Active vol AND `fwd_dispersion >= Q_0.75` AND `fwd_sync <= Q_0.35` |
| 4 | `TREND_ORDERLY` | Active vol AND `fwd_path_efficiency >= Q_0.67` AND `fwd_variance_ratio > 1.0` |
| 5 | `RANGE_ACTIVE` | Remaining active two-way market states |

Every quantile boundary (`Q_0.40`, `Q_0.67`, `Q_0.75`, `Q_0.85`) is computed **strictly causally** from trailing observations `<= t0` (`assert_threshold_causality` enforces bit-exact prefix invariance). Zero LLM-as-judge labels or subjective human tags exist anywhere in the ground-truth pipeline.

---

## 2. Dual-Mode Contamination Immunity

### `Replay-DeID` (Zero-Leakage Historical Out-of-Sample Evaluation)
1. **Calendar Erasure:** Every `as_of_utc` and event timestamp is shifted to `SYNTHETIC_EPOCH` (`2000-01-01T00:00:00Z`).
2. **Scale-Free Normalization:** Raw price levels (`close`, `mark`, `spot`, `vwap`) are stripped; only relative features (`_z`, `_bps`, `_ratio`, `_ret`) survive.
3. **Entity & Asset Scrubbing:** Tickers (`BTC → CRYPTO_ASSET_01`, `xyz:NVDA → EQUITY_ASSET_02`), venues (`Hyperliquid/Deribit → VENUE_REF`), and macro entities (`FOMC → CENTRAL_BANK_ALPHA`) are scrubbed and verified by `audit_no_leakage`.
4. **Chronological 24h Purge Gap:** An explicit 6-step (`24h`) embargo purge separates `train` and `test` splits so no target horizon in `train` overlaps any window in `test`.

### `Live-Commit` (Cryptographic Commit-Before-Close)
1. Automated snapshots publish sealed `LivePacketRecord` objects at closed 4h UTC boundaries.
2. Entrants commit `SHA256(RegimeForecast)` on or before `as_of_utc + 15m`.
3. After `settles_after_utc = as_of_utc + horizon`, public candles settle the window against the **pre-frozen** trailing quantile thresholds saved before `t0`.

---

## 3. All Six Quantitative Scoring Pillars

1. **Proper Multi-Class Brier, BSS & `0–100 Regime Index`:**
   $$\text{BS} = \frac{1}{N}\sum_{i=1}^N \sum_{c=1}^5 (p_{ic} - \mathbf{1}[y_i = c])^2, \qquad \text{BSS} = 1 - \frac{\text{BS}_{\text{model}}}{\text{BS}_{\text{session\_clim}}}$$
   $$\text{Regime Index} = \operatorname{clip}\!\left(50 + 100 \cdot \text{BSS}_{\text{session\_clim}},\; 0,\; 100\right)$$
   - `50.0` = strictly past-only **Session-Aware Climatology** anchor.
   - Equal-weight composite averages across 4 slices (`crypto-24x7/4h`, `crypto-24x7/24h`, `tokenized-stocks/4h`, `tokenized-stocks/24h`), paired with the **Worst-Track Floor** (`min` slice score) and 1,000-resample **circular block-bootstrap 95% CIs** (`block_len=6`).
2. **Calibration & Epistemic Honesty:** Exact finite-bin **Murphy decomposition**, **Top-1 ECE**, out-of-fold PAVA **Isotonic Calibration**, and **Epistemic Uncertainty–Error Spearman ρ**.
3. **Causal Stress Suite (`RegimeBench-CF`):** Controlled perturbations (`vol_stress_spike`, `quiet_compression`, `dispersion_decoupling`, `trend_persistence_surge`, `macro_shock_stress`) verifying monotonic probability sensitivity.
4. **Zero-Parameter Economic Utility Overlay:** Fixed deterministic risk governor (`exposure = clip(1 - P(STRESS) - 0.5*P(QUIET), 0, 1)` + momentum vs. mean-reversion sleeve weight `P(TREND)/(P(TREND)+P(RANGE))`, net of `4 bps` crypto / `6 bps` stock baseline fees plus session-tiered HIP-3 sensitivity: `6 bps` US RTH / `10 bps` extended / `18 bps` weekend-closed) measuring **Drawdown Reduction (%)** and **Stress Tail-Loss Avoidance (%)**.
5. **`4h` vs `24h` Horizon Coherence:** Audits transition hazard monotonicity (`H_24h >= H_4h - 0.05`) and unscheduled `Quiet (4h) -> Stress (24h)` logical contradictions.
   - *Overlapping-Window Empirical Base-Rate Note:* Because `Replay-v1` steps every `4h`, non-overlapping `4h` windows empirically transition `~55–64%` (`crypto-24x7` `63.7%`, `tokenized-stocks` `55.4%` on `test`) whereas 20h-overlapping `24h` windows transition `~16–20%` (`crypto-24x7` `20.0%`, `tokenized-stocks` `17.5%` on `test`). Well-calibrated empirical models (`Session Climatology`, `Walk-Forward GBDT`, `Open Hybrid Harness`) therefore naturally emit lower raw `24h` hazard than `4h` under the frozen `v1` Pillar-5 check (`Coherence ~49–50`). `v0.4` will introduce an overlap-normalized excess-hazard diagnostic alongside the frozen `v1` metric.
6. **Cost & Latency Pareto Frontier:** Tracks estimated `$/1k` windows and `p95` inference latency across cloud APIs, CLI runners, classical ML, and local OpenAI-compatible `--adapter mlx` endpoints (`mlx_lm.server` / `vllm-mlx`).

## 4. `RegimeBench-Micro` Intraday Execution Suite (`5m` · `30m` · `1h`)

For execution-sensitive and high-frequency strategies, **`datasets/replay-micro-v1`** applies the exact same zero-leakage causal physics across sub-hour bars (`1m` bars for `5m`; `5m` bars for `30m` and `1h`) plus 6 scale-free microstructure signals:
- **`ofi_proxy_z`**, **`parkinson_vol_ratio`**, **`amihud_illiq_z`**, **`micro_jump_rate`**, **`spread_proxy_bps`**, **`toxicity_score`** (alongside live scale-free `l2Book` spread/imbalance collector support).
- **Dedicated Execution Metrics (`MicroExecutionReport`):** **Latency SLA Pass Rate** (`p95 <= 200ms` on `5m`, `<= 500ms` on `30m`, `<= 5,000ms` on `1h`), **Stress Early-Warning Recall**, **False Alarm Rate**, **State Churn Ratio**, **Quote Protection (bps)**, and weighted **Micro Readiness (`0–100`)**.
- **Two-Speed Model Guidance:** Synchronous LLM harnesses excel at `1h` / `4h` / `24h` macro-semantic climate (`2–5s` latency), while `<1ms` quantitative algorithms (`Hawkes Intensity`, `Walk-Forward Logistic (L2)`, `EWMA-Markov`, `Walk-Forward GBDT`) govern `5m` and `30m` execution inside that climate prior.
