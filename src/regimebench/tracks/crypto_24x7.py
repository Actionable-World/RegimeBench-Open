"""Track 1 (`crypto-24x7`): 24/7 liquid crypto majors + Deribit DVOL + perp funding."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime

from regimebench.collectors.hyperliquid import DEFAULT_CRYPTO_SYMBOLS, FundingPoint
from regimebench.schemas import ScalarValue, SignalItem
from regimebench.taxonomy import Horizon, HourlyBar, PhysicsSnapshot, TaxonomyThresholds
from regimebench.tracks.base import BuiltWindowSample, TrackSpec, build_track_window_samples

CRYPTO_TRACK_SPEC = TrackSpec(
    track_id="crypto-24x7",
    display_name="Crypto 24/7 Perpetuals",
    symbols=DEFAULT_CRYPTO_SYMBOLS,
    round_trip_cost_bps=4.0,
    fee_bps=4.0,
    uses_us_sessions=False,
    description=(
        "Continuous 24/7 crypto majors (BTC, ETH, SOL) on Hyperliquid enriched with "
        "perpetual funding rates and Deribit DVOL implied volatility."
    ),
)


def _dvol_stats(
    series: Sequence[tuple[int, float]], ts_ms: int, idx: int
) -> tuple[float, float, float]:
    val = series[idx][1]
    look_start = max(0, idx - 180)
    past = [v for _, v in series[look_start:idx]]
    if len(past) >= 5:
        mean_v = sum(past) / len(past)
        sd_v = math.sqrt(max(0.0, sum((x - mean_v) ** 2 for x in past) / len(past)))
        z = (val - mean_v) / sd_v if sd_v > 1e-6 else 0.0
    else:
        z = 0.0
    chg_24h = 0.0
    for j in range(idx - 1, -1, -1):
        if ts_ms - series[j][0] >= 24 * 3_600_000:
            chg_24h = val - series[j][1]
            break
    return val, max(-6.0, min(6.0, z)), chg_24h


def build_crypto_samples(
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    funding_by_sym: Mapping[str, Mapping[int, FundingPoint]],
    dvol_btc: Mapping[int, float],
    dvol_eth: Mapping[int, float],
    *,
    horizon: Horizon,
    warmup_windows: int = 90,
    thresholds_cfg: TaxonomyThresholds | None = None,
) -> list[BuiltWindowSample]:
    """Construct de-identified samples for `crypto-24x7`."""
    btc_sorted = sorted(dvol_btc.items())
    eth_sorted = sorted(dvol_eth.items())
    btc_idx_map = {ts: i for i, (ts, _) in enumerate(btc_sorted)}
    eth_idx_map = {ts: i for i, (ts, _) in enumerate(eth_sorted)}

    def _extra_exo(
        as_of_utc: datetime,
        ts_ms: int,
        snap: PhysicsSnapshot,
        max_ret_sigma: float,
        fund_z: float,
    ) -> tuple[dict[str, ScalarValue], list[SignalItem]]:
        out: dict[str, ScalarValue] = {}
        events: list[SignalItem] = []

        # Nearest strictly causal DVOL point <= ts_ms
        b_i = btc_idx_map.get(ts_ms)
        if b_i is None:
            for cand_i in range(len(btc_sorted) - 1, -1, -1):
                if btc_sorted[cand_i][0] <= ts_ms:
                    b_i = cand_i
                    break
        e_i = eth_idx_map.get(ts_ms)
        if e_i is None:
            for cand_i in range(len(eth_sorted) - 1, -1, -1):
                if eth_sorted[cand_i][0] <= ts_ms:
                    e_i = cand_i
                    break

        if b_i is not None:
            b_val, b_z, b_chg = _dvol_stats(btc_sorted, ts_ms, b_i)
            out["dvol_c1_z"] = round(b_z, 4)
            out["dvol_c1_24h_chg"] = round(b_chg, 3)
            # Annualized DVOL percentage vs annualized hourly RV percentage ratio
            rv_ann = snap.step_return_sigma * math.sqrt(8760.0) * 100.0
            out["iv_rv_ratio"] = round(min(5.0, b_val / max(1.0, rv_ann)), 4)
        else:
            out["dvol_c1_z"] = 0.0
            out["dvol_c1_24h_chg"] = 0.0
            out["iv_rv_ratio"] = 1.0

        if e_i is not None:
            _, e_z, _ = _dvol_stats(eth_sorted, ts_ms, e_i)
            out["dvol_c2_z"] = round(e_z, 4)
        else:
            out["dvol_c2_z"] = 0.0

        if abs(fund_z) >= 2.0:
            events.append(
                SignalItem.build(
                    signal_id="perp_funding_extreme",
                    source="perp_microstructure",
                    published_utc=as_of_utc,
                    ingested_utc=as_of_utc,
                    summary=f"Perpetual funding rate crowding extreme detected (funding_z={fund_z:.2f}).",
                    payload={"funding_z": round(fund_z, 3)},
                )
            )
        return out, events

    return build_track_window_samples(
        CRYPTO_TRACK_SPEC,
        aligned_bars,
        funding_by_sym,
        horizon=horizon,
        warmup_windows=warmup_windows,
        thresholds_cfg=thresholds_cfg,
        session_fn=None,
        extra_exo_fn=_extra_exo,
    )
