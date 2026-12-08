# Tracks & Public Data Feeds (`RegimeBench-Open v0.1`)

## Why Separate Crypto and Tokenized US Stocks?

One core empirical finding behind **RegimeBench-Open** is that 24/7 perpetual crypto markets and 24/7 on-chain tokenized US equities operate under **fundamentally different market physics**, even when traded side-by-side on the same settlement infrastructure:

| Dimension | Track 1: `crypto-24x7` | Track 2: `tokenized-stocks` |
|---|---|---|
| **Public Assets (v1)** | `BTC`, `ETH`, `SOL` (Hyperliquid native perps) | `xyz:XYZ100`, `xyz:NVDA`, `xyz:TSLA`, `xyz:AAPL`, `xyz:META`, `xyz:AMZN` (Hyperliquid HIP-3) |
| **Exogenous Anchors** | Perpetual funding rates (`fundingHistory`) + Deribit `BTC` / `ETH` DVOL implied vol | Perp funding + `America/New_York` equity session calendar + public 2025–2027 FOMC/CPI/NFP release times |
| **Round-Trip Friction Floor** | `4.0 bps` | `6.0 bps` |
| **Dominant Regime Drivers** | Leverage crowding, IV/RV volatility risk premium, cross-major contagion | US RTH open/close, 08:30 ET macro jumps (`session_macro_830`), weekend/holiday off-hours illiquidity |
| **Evaluation Failure Mode** | Session heuristics alone fail (`BTC/ETH` trade continuously) | Unconditioned crypto priors miss weekend sub-cost compression & scheduled macro repricing |

## Multi-Horizon Two-Speed Governance

To prevent models from gaming the headline leaderboard by excelling at US market hours while failing on continuous crypto (or excelling at daily carry while failing sub-second execution):
1. **Core Swing Suite (`Replay-v1`, `1h` bars):** Both tracks are scored across `4h` (tactical) and `24h` (carry) horizons (`4` slices total, `960` OOS + `100` CF).
2. **`RegimeBench-Micro` Suite (`Replay-Micro-v1`, `1m`/`5m` sub-bars):** Both tracks are scored across **`5m`** (`<= 200ms` SLA), **`30m`** (`<= 500ms` SLA), and **`1h`** (`<= 5,000ms` SLA) (`6` slices total, `1,200` OOS + `150` CF) with execution safety metrics (SLA pass rate, Stress early-warning recall, False Alarm Rate, Churn ratio, Quote protection bps).
3. **Headline Metrics:** Reports the **equal-weight Composite Regime Index** alongside the **Worst-Track Floor** (`min` slice score), paired with per-horizon **Best-Fit Strategy Directives**.

## Active Track Extensions (`v0.3`)
- **`commodities-fx` (Live in `RegimeBench-Live`):** 24/7 on-chain Hyperliquid HIP-3 commodities & macro FX perpetuals (`xyz:GOLD`, `xyz:SILVER`, `xyz:CL`, `xyz:JPY`, `xyz:EUR`), sharing `6.0 bps` baseline / `6/10/18 bps` session-tiered friction and US macro release calendars (`FOMC` / `CPI` / `NFP`).
- **`1h` Live-Commit & Settlement (`Live`):** Alongside `4h`/`24h` swings settled on `1h` bars, `RegimeBench-Live` now snapshots and settles closed `1h` packets built from `5m` sub-bars across `crypto-24x7`, `tokenized-stocks`, and `commodities-fx`.

## Planned Future Track Extensions (`v0.4`+)
- **`cross-asset`:** Joint crypto × equity × commodity macro-contagion and weekend gap resolution windows.
- **`us-equities-rth`:** Traditional cash-equity / ETF (`SPY`, `QQQ`, `NVDA`, `TSLA`) benchmark for TradFi comparisons.
