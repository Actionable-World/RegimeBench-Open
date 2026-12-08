"""Track 3 (`commodities-fx`, v0.3): 24/7 HIP-3 tokenized commodities & macro FX perpetuals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from regimebench.collectors.hyperliquid import (
    DEFAULT_COMMODITY_FX_SYMBOLS,
    FundingPoint,
)
from regimebench.collectors.macro_calendar import classify_us_equity_session
from regimebench.taxonomy import Horizon, HourlyBar, TaxonomyThresholds
from regimebench.tracks.base import BuiltWindowSample, TrackSpec, build_track_window_samples
from regimebench.tracks.tokenized_equities import build_us_session_exogenous

COMMODITIES_FX_TRACK_SPEC = TrackSpec(
    track_id="commodities-fx",
    display_name="Commodities & FX 24/7",
    symbols=DEFAULT_COMMODITY_FX_SYMBOLS,
    round_trip_cost_bps=6.0,
    fee_bps=6.0,
    uses_us_sessions=True,
    description=(
        "24/7 on-chain tokenized commodities and macro FX perpetuals (Hyperliquid HIP-3 "
        "xyz:GOLD, xyz:SILVER, xyz:CL, xyz:JPY, xyz:EUR) with macro release calendars and "
        "session-tiered off-hours illiquidity pricing."
    ),
)


def build_commodities_fx_samples(
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    funding_by_sym: Mapping[str, Mapping[int, FundingPoint]],
    *,
    horizon: Horizon,
    warmup_windows: int = 90,
    thresholds_cfg: TaxonomyThresholds | None = None,
) -> list[BuiltWindowSample]:
    """Construct de-identified samples for `commodities-fx`."""
    return build_track_window_samples(
        COMMODITIES_FX_TRACK_SPEC,
        aligned_bars,
        funding_by_sym,
        horizon=horizon,
        warmup_windows=warmup_windows,
        thresholds_cfg=thresholds_cfg,
        session_fn=classify_us_equity_session,
        extra_exo_fn=build_us_session_exogenous,
    )
