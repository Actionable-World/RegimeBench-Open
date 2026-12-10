# Launch Thread Draft — X / Twitter (`RegimeBench-Open`)

**Authors:** Thomas & Sean (Actionable-World)

---

**1/**
Why does GPT-6 score **85.0%** on causal market stress tests yet lose to a 1990s Markov filter (`53.90`) and HistGBM (`55.33`) on Brier score?

That **Calibration Paradox** is the headline empirical discovery from **RegimeBench-Open** — our open, contamination-resistant benchmark spanning **`4h`/`24h`** swing & **`RegimeBench-Micro` (`5m`/`30m`/`1h`)** execution horizons across **24/7 Crypto** and **Tokenized US Stocks (HIP-3)**. 🧵👇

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
Verified `Replay-v1` & `Replay-Micro-v1` scoreboard (`50.00` = Session Climatology):
🥇 **`Open Hybrid Harness (Sonnet 5.5)`** [`Open Agent Harness`]: **56.44 Index** — **`0.0617` ECE & `94.0%` CF**
🥈 `Walk-Forward GBDT` [`Non-LLM Algorithm`]: **55.33 Index** (`ECE 0.0646`) — **23.0% CF**
🥉 **`Open Hybrid Harness (Codex GPT-6 Luna)`** [`Open Agent Harness`]: **54.54 Index** (`+12.69` vs bare Codex, `0.0972` ECE, `82.0%` CF)
4️⃣ `EWMA-Markov Filter` [`Non-LLM Baseline`]: **53.90 Index** (`67.0%` CF)
5️⃣ `Open Starter Harness` [`Open Agent Harness`]: **52.53 Index** (`84.0%` CF)
6️⃣ `Claude Sonnet 5.5` [`Fair-Prompt LLM`]: **51.19 Index** (`80.0%` CF, `82.1 Coh`)
1️⃣1️⃣ `Codex GPT-6 Luna` [`Fair-Prompt LLM`]: **41.85 Index** (`85.0%` CF, `ECE 0.2030`)

On `Replay-Micro-v1` (`5m`·`30m`·`1h`), bare `Sonnet 5.5` fails sub-sec SLAs (`52.67` Index, `5m` `40.49`) while **`Open Hybrid Micro Harness`** (sub-ms `5m`/`30m` + frontier `1h`) hits **#1 at 60.23 (Claude `1h`, 100% SLA)** and **#4 at 58.54 (Codex `1h`)**!

**7/**
Every entry is scored across 6 pillars:
- 0–100 Regime Index + Worst-Track Floor (`min` slice score)
- Murphy Reliability/Resolution & Top-1 ECE
- `RegimeBench-CF` Counterfactual Stress Probes
- Zero-Parameter Economic Utility (DD reduction & stress tail-loss avoidance net of fees)
- `4h` vs `24h` Horizon Coherence
- Cost (`$/1k windows`) & `p50` Latency Pareto frontier

**8/**
Explore the live portal (`https://actionable-world.github.io/RegimeBench-Open/`) or run locally in 3 commands (Apache-2.0 · CC-BY-4.0):
```bash
uv tool install regimebench
regimebench eval --dataset datasets/replay-v1 --submission-id my_model \
  --adapter claude-cli --model sonnet --prompt-mode fair --batch-size 10 \
  --out submissions/community/my_model
regimebench verify submissions/community/my_model
```
(Also supports `openrouter`, `openai`, `anthropic`, `ollama`, and `codex-cli`.) Built by **Thomas & Sean** (`Actionable-World/RegimeBench-Open`). PRs & frontier runs welcome! 🚀
