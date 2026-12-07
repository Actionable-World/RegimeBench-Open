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

## Benchmark Track Governance

To prevent models from gaming the headline leaderboard by excelling at US market hours while failing on continuous crypto (or vice versa):
1. Both tracks are scored across **both `4h` and `24h` horizons** (`4` slices total).
2. Headline ranking reports the **equal-weight Composite Regime Index** alongside the **Worst-Track Floor** (`min` slice score).

## Planned Track Extensions (`v0.2` – `v0.3`)
- **`cross-asset`:** Joint crypto × equity macro-contagion and weekend gap resolution windows.
- **`us-equities-rth`:** Traditional cash-equity / ETF (`SPY`, `QQQ`, `NVDA`, `TSLA`) benchmark for TradFi comparisons.
- **`commodities-fx`:** On-chain tokenized commodities (`GOLD`, `SILVER`, `CL`) and major FX perpetuals.
