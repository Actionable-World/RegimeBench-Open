"""Track 2 (`tokenized-stocks`): 24/7 HIP-3 tokenized US equities + session/macro physics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime

from regimebench.collectors.hyperliquid import (
    DEFAULT_TOKENIZED_STOCK_SYMBOLS,
    FundingPoint,
)
from regimebench.collectors.macro_calendar import (
    classify_us_equity_session,
    get_imminent_macro_events,
)
from regimebench.schemas import ScalarValue, SignalItem
from regimebench.taxonomy import Horizon, HourlyBar, PhysicsSnapshot, TaxonomyThresholds
from regimebench.tracks.base import BuiltWindowSample, TrackSpec, build_track_window_samples

TOKENIZED_STOCKS_TRACK_SPEC = TrackSpec(
    track_id="tokenized-stocks",
    display_name="Tokenized Stocks 24/7",
    symbols=DEFAULT_TOKENIZED_STOCK_SYMBOLS,
    round_trip_cost_bps=6.0,
    fee_bps=6.0,
    uses_us_sessions=True,
    description=(
        "24/7 on-chain tokenized US stocks and index perpetuals (Hyperliquid HIP-3 "
        "xyz:XYZ100, xyz:NVDA, xyz:TSLA, xyz:AAPL, xyz:META, xyz:AMZN) with "
        "US market-session structure and scheduled FOMC/CPI/NFP macro calendars."
    ),
)


def build_tokenized_stock_samples(
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    funding_by_sym: Mapping[str, Mapping[int, FundingPoint]],
    *,
    horizon: Horizon,
    warmup_windows: int = 90,
    thresholds_cfg: TaxonomyThresholds | None = None,
) -> list[BuiltWindowSample]:
    """Construct de-identified samples for `tokenized-stocks`."""

    def _extra_exo(
        as_of_utc: datetime,
        ts_ms: int,
        snap: PhysicsSnapshot,
        max_ret_sigma: float,
        fund_z: float,
    ) -> tuple[dict[str, ScalarValue], list[SignalItem]]:
        ctx = classify_us_equity_session(as_of_utc)
        out: dict[str, ScalarValue] = {}
        events: list[SignalItem] = []

        if ctx.session_weekend:
            events.append(
                SignalItem.build(
                    signal_id="us_underlying_closed",
                    source="equity_session_calendar",
                    published_utc=as_of_utc,
                    ingested_utc=as_of_utc,
                    summary=(
                        "Primary US cash equity venues are closed (weekend or holiday); "
                        "tokenized on-chain books exhibit elevated illiquidity / gap risk."
                    ),
                    payload={"hours_to_us_open": ctx.hours_to_us_open},
                )
            )
        elif ctx.session_macro_830:
            events.append(
                SignalItem.build(
                    signal_id="us_preopen_macro_window",
                    source="equity_session_calendar",
                    published_utc=as_of_utc,
                    ingested_utc=as_of_utc,
                    summary=(
                        "Decision boundary enters the 08:30 ET macro release and US RTH open "
                        "repricing window."
                    ),
                    payload={"hours_to_us_open": ctx.hours_to_us_open},
                )
            )

        imminent = get_imminent_macro_events(as_of_utc, within_hours=24.0)
        if imminent:
            ev, delta_h = imminent[0]
            events.append(
                SignalItem.build(
                    signal_id="scheduled_macro_catalyst",
                    source="macro_release_calendar",
                    published_utc=as_of_utc,
                    ingested_utc=as_of_utc,
                    summary=f"{ev.title} Scheduled in {delta_h:.1f} hours.",
                    payload={"hours_to_release": round(delta_h, 2), "category": ev.category},
                )
            )

        return out, events

    return build_track_window_samples(
        TOKENIZED_STOCKS_TRACK_SPEC,
        aligned_bars,
        funding_by_sym,
        horizon=horizon,
        warmup_windows=warmup_windows,
        thresholds_cfg=thresholds_cfg,
        session_fn=classify_us_equity_session,
        extra_exo_fn=_extra_exo,
    )
