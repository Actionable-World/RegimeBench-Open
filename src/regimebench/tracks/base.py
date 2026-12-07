"""Pluggable TrackSpec registry and shared point-in-time feature builder."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from regimebench.collectors.hyperliquid import FundingPoint
from regimebench.collectors.macro_calendar import SessionContext
from regimebench.deidentify import deidentify_packet
from regimebench.schemas import MarketPacket, ScalarValue, SignalItem, TrackId
from regimebench.taxonomy import (
    HORIZON_TO_HOURS,
    ForwardPhysicsWindow,
    Horizon,
    HourlyBar,
    PhysicsSnapshot,
    RegimeState,
    TaxonomyThresholds,
    compute_causal_thresholds,
    compute_physics_from_bars,
    label_forward_regime,
)


@dataclass(frozen=True, slots=True)
class TrackSpec:
    """Declarative specification for one benchmark asset-class track."""

    track_id: TrackId
    display_name: str
    symbols: tuple[str, ...]
    round_trip_cost_bps: float
    fee_bps: float
    uses_us_sessions: bool
    description: str


@dataclass(frozen=True, slots=True)
class BuiltWindowSample:
    """Internal pre-de-identification sample used to assemble a sealed corpus split."""

    step_index: int
    real_ts_ms: int
    track_id: TrackId
    horizon: Horizon
    session_bucket: str
    raw_packet: MarketPacket
    deidentified_packet: MarketPacket
    ground_truth_state: RegimeState
    transition_realized: bool
    tail_shock_realized: bool
    forward_basket_return: float
    past_4h_return: float


def _rolling_z(series: Sequence[float], idx: int, *, window: int = 180) -> float:
    start = max(0, idx - window + 1)
    vals = [x for x in series[start : idx + 1] if math.isfinite(x)]
    if len(vals) < 5:
        return 0.0
    mean_v = sum(vals[:-1] if len(vals) > 1 else vals) / max(1, len(vals) - 1)
    var_v = sum((x - mean_v) ** 2 for x in vals[:-1]) / max(1, len(vals) - 1)
    sd = math.sqrt(max(0.0, var_v))
    if sd <= 1e-12:
        return 0.0
    return max(-6.0, min(6.0, (series[idx] - mean_v) / sd))


def _basket_log_ret(
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    symbols: Sequence[str],
    bar_index: int,
    lookback_hours: int,
) -> float:
    if bar_index - lookback_hours < 0:
        return 0.0
    tot = 0.0
    for sym in symbols:
        p0 = aligned_bars[sym][bar_index - lookback_hours].close
        p1 = aligned_bars[sym][bar_index].close
        if p0 > 0.0 and p1 > 0.0:
            tot += math.log(p1 / p0)
    return tot / len(symbols)


def _utc_session_bucket(dt_utc: datetime) -> str:
    h = dt_utc.hour
    if 0 <= h < 7:
        return "asia_session"
    if 7 <= h < 13:
        return "europe_session"
    if 13 <= h < 21:
        return "us_hours"
    return "late_us_crossover"


def build_track_window_samples(
    spec: TrackSpec,
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    funding_by_sym: Mapping[str, Mapping[int, FundingPoint]],
    *,
    horizon: Horizon,
    step_hours: int = 4,
    warmup_windows: int = 90,
    thresholds_cfg: TaxonomyThresholds | None = None,
    session_fn: object | None = None,
    extra_exo_fn: object | None = None,
) -> list[BuiltWindowSample]:
    """Build strictly causal point-in-time packets and forward labels along aligned bars."""
    symbols = tuple(sorted(aligned_bars.keys()))
    total_bars = len(aligned_bars[symbols[0]])
    horizon_hours = HORIZON_TO_HOURS[horizon]
    cfg = thresholds_cfg if thresholds_cfg is not None else TaxonomyThresholds()

    start_bar = max(168, horizon_hours + 1)
    bar_indices: list[int] = []
    snapshots: list[PhysicsSnapshot] = []
    forwards: list[ForwardPhysicsWindow] = []
    snaps_4h: list[PhysicsSnapshot] = []
    snaps_24h: list[PhysicsSnapshot] = []

    # Step uniformly along UTC-aligned bar indices (`ts_ms % (step_hours * 3600_000) == 0`)
    for idx in range(start_bar, total_bars - horizon_hours):
        ts_ms = aligned_bars[symbols[0]][idx].ts_ms
        if ts_ms % (step_hours * 3_600_000) != 0:
            continue
        pair_h = compute_physics_from_bars(
            aligned_bars,
            bar_index=idx,
            horizon_hours=horizon_hours,
            round_trip_cost_bps=spec.round_trip_cost_bps,
        )
        pair_4 = compute_physics_from_bars(
            aligned_bars,
            bar_index=idx,
            horizon_hours=4,
            round_trip_cost_bps=spec.round_trip_cost_bps,
        )
        pair_24 = compute_physics_from_bars(
            aligned_bars,
            bar_index=idx,
            horizon_hours=24,
            round_trip_cost_bps=spec.round_trip_cost_bps,
        )
        if pair_h is None or pair_4 is None or pair_24 is None:
            continue
        bar_indices.append(idx)
        snapshots.append(pair_h[0])
        forwards.append(pair_h[1])
        snaps_4h.append(pair_4[0])
        snaps_24h.append(pair_24[0])

    if not bar_indices:
        return []

    thresholds = compute_causal_thresholds(snapshots, cfg)
    raw_labels = [
        label_forward_regime(th, fw, cfg) for th, fw in zip(thresholds, forwards, strict=True)
    ]

    # Compute transition flags over ready labels
    transitions: list[bool | None] = [None] * len(raw_labels)
    prev_ready: RegimeState | None = None
    for i, lbl in enumerate(raw_labels):
        if lbl.ready and lbl.state is not None:
            transitions[i] = False if prev_ready is None else (lbl.state != prev_ready)
            prev_ready = lbl.state

    # Rolling z-score inputs across steps
    vols_h = [s.realized_vol for s in snapshots]
    disps_h = [s.dispersion for s in snapshots]
    funding_means: list[float] = []
    vol_ratios: list[float] = []
    for idx in bar_indices:
        ts_ms = aligned_bars[symbols[0]][idx].ts_ms
        f_vals = [
            funding_by_sym.get(sym, {}).get(ts_ms, FundingPoint(ts_ms, 0.0, 0.0)).funding_rate
            for sym in symbols
        ]
        funding_means.append((sum(f_vals) / len(f_vals)) * 10_000.0)
        # Trailing 4h volume vs trailing 7-day average 4h volume
        v4 = sum(
            sum(aligned_bars[sym][j].volume for j in range(idx - 3, idx + 1)) for sym in symbols
        )
        v168 = (
            sum(
                sum(aligned_bars[sym][j].volume for j in range(idx - 167, idx + 1))
                for sym in symbols
            )
            / 42.0
        )
        vol_ratios.append(v4 / max(1e-9, v168))

    settled_lag = max(1, horizon_hours // step_hours)
    samples: list[BuiltWindowSample] = []

    for step_i, bar_idx in enumerate(bar_indices):
        lbl = raw_labels[step_i]
        trans = transitions[step_i]
        if step_i < warmup_windows or not lbl.ready or lbl.state is None or trans is None:
            continue

        snap = snapshots[step_i]
        snap4 = snaps_4h[step_i]
        snap24 = snaps_24h[step_i]
        fwd = forwards[step_i]
        ts_ms = snap.ts_ms
        as_of_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)

        rv_z = _rolling_z(vols_h, step_i)
        disp_z = _rolling_z(disps_h, step_i)
        fund_z = _rolling_z(funding_means, step_i)
        rv_ratio_short_long = snap4.realized_vol / max(1e-6, snap24.realized_vol)

        # Past 4h max single-hour abs basket return relative to step_return_sigma
        past4_abs = 0.0
        for h in range(bar_idx - 3, bar_idx + 1):
            mean_step = sum(
                math.log(
                    max(1e-12, aligned_bars[sym][h].close)
                    / max(1e-12, aligned_bars[sym][h - 1].close)
                )
                for sym in symbols
            ) / len(symbols)
            past4_abs = max(past4_abs, abs(mean_step))
        max_ret_sigma = min(10.0, past4_abs / max(1e-6, snap.step_return_sigma))

        # Past 4h basket cumulative high-low range relative to round-trip cost
        past_4h_ret = _basket_log_ret(aligned_bars, symbols, bar_idx, 4)
        past_24h_ret = _basket_log_ret(aligned_bars, symbols, bar_idx, 24)
        past4_range_bps = sum(
            (
                (
                    max(aligned_bars[sym][j].high for j in range(bar_idx - 3, bar_idx + 1))
                    - min(aligned_bars[sym][j].low for j in range(bar_idx - 3, bar_idx + 1))
                )
                / max(1e-9, aligned_bars[sym][bar_idx].close)
            )
            * 10_000.0
            for sym in symbols
        ) / len(symbols)
        range_cost_ratio = min(50.0, past4_range_bps / max(0.5, spec.round_trip_cost_bps))

        # Strictly causally settled prior state (ended at or before `as_of_utc`)
        settled_idx = step_i - settled_lag
        prev_settled_lbl = raw_labels[settled_idx] if settled_idx >= 0 else None
        prev_state = (
            prev_settled_lbl.state
            if (prev_settled_lbl is not None and prev_settled_lbl.state is not None)
            else "RANGE_ACTIVE"
        )
        dwell = 1
        k = settled_idx - 1
        while k >= 0 and raw_labels[k].state == prev_state:
            dwell += 1
            k -= 1

        # Cross-sectional single-asset dispersion of past 4h returns in bps
        asset_4h_rets = [
            math.log(
                max(1e-12, aligned_bars[sym][bar_idx].close)
                / max(1e-12, aligned_bars[sym][bar_idx - 4].close)
            )
            * 10_000.0
            for sym in symbols
        ]
        cs_spread_bps = max(asset_4h_rets) - min(asset_4h_rets) if asset_4h_rets else 0.0

        micro: dict[str, ScalarValue] = {
            "rv_z": round(rv_z, 4),
            "rv_ratio_short_long": round(min(5.0, rv_ratio_short_long), 4),
            "step_vol_bps": round(snap.step_return_sigma * 10_000.0, 3),
            "max_ret_sigma": round(max_ret_sigma, 4),
            "path_efficiency": round(snap.path_efficiency, 4),
            "er_4h": round(snap4.path_efficiency, 4),
            "er_24h": round(snap24.path_efficiency, 4),
            "disp_z": round(disp_z, 4),
            "sync": round(snap.sync, 4),
            "range_cost_ratio": round(range_cost_ratio, 4),
            "past_4h_ret_bps": round(past_4h_ret * 10_000.0, 2),
            "past_24h_ret_bps": round(past_24h_ret * 10_000.0, 2),
            "cs_spread_bps": round(cs_spread_bps, 2),
            "volume_ratio": round(min(10.0, vol_ratios[step_i]), 4),
            "event_jump": max_ret_sigma >= 2.5,
            "prev_settled_state": prev_state,
            "prev_state_dwell": dwell,
        }

        exo: dict[str, ScalarValue] = {
            "funding_mean_bps": round(funding_means[step_i], 4),
            "funding_z": round(fund_z, 4),
            "round_trip_cost_bps": spec.round_trip_cost_bps,
        }
        events: list[SignalItem] = [
            SignalItem.build(
                signal_id="market_state_summary",
                source=f"{spec.track_id}_aggregator",
                published_utc=as_of_utc,
                ingested_utc=as_of_utc,
                summary=(
                    f"Trailing {horizon} physics shows rv_z={rv_z:.2f}, path_eff={snap.path_efficiency:.2f}, "
                    f"disp_z={disp_z:.2f}, prev_settled={prev_state}."
                ),
                payload={"rv_z": round(rv_z, 3), "path_eff": round(snap.path_efficiency, 3)},
            )
        ]

        session_bucket = _utc_session_bucket(as_of_utc)
        if callable(session_fn):
            ctx = session_fn(as_of_utc)
            assert isinstance(ctx, SessionContext)
            session_bucket = ctx.session_bucket
            exo["session_bucket"] = ctx.session_bucket
            exo["session_rth"] = ctx.session_rth
            exo["session_weekend"] = ctx.session_weekend
            exo["session_macro_830"] = ctx.session_macro_830
            exo["hours_to_us_open"] = ctx.hours_to_us_open
            exo["hours_to_macro_event"] = ctx.hours_to_macro_event
            exo["imminent_macro_4h"] = ctx.imminent_macro_4h
            exo["imminent_macro_24h"] = ctx.imminent_macro_24h
        else:
            exo["session_bucket"] = session_bucket
            exo["session_rth"] = False
            exo["session_weekend"] = as_of_utc.weekday() >= 5
            exo["session_macro_830"] = False

        if callable(extra_exo_fn):
            extra_map, extra_events = extra_exo_fn(as_of_utc, ts_ms, snap, max_ret_sigma, fund_z)
            for k, v in extra_map.items():
                exo[k] = v
            events.extend(extra_events)

        if max_ret_sigma >= 2.5 or rv_z >= 2.0:
            events.append(
                SignalItem.build(
                    signal_id="vol_jump_alert",
                    source="microstructure_monitor",
                    published_utc=as_of_utc,
                    ingested_utc=as_of_utc,
                    summary=(
                        f"Elevated volatility regime detected: rv_z={rv_z:.2f}, "
                        f"max_ret_sigma={max_ret_sigma:.2f}."
                    ),
                    payload={"rv_z": round(rv_z, 3), "max_ret_sigma": round(max_ret_sigma, 3)},
                )
            )

        raw_packet = MarketPacket.build(
            track_id=spec.track_id,
            as_of_utc=as_of_utc,
            horizon=horizon,
            universe=symbols,
            market_microstructure=micro,
            structured_exogenous=exo,
            semantic_events=tuple(events),
            is_deidentified=False,
        )
        deid_bundle = deidentify_packet(raw_packet)

        samples.append(
            BuiltWindowSample(
                step_index=step_i,
                real_ts_ms=ts_ms,
                track_id=spec.track_id,
                horizon=horizon,
                session_bucket=session_bucket,
                raw_packet=raw_packet,
                deidentified_packet=deid_bundle.packet,
                ground_truth_state=lbl.state,
                transition_realized=trans,
                tail_shock_realized=bool(lbl.tail_shock_realized),
                forward_basket_return=fwd.forward_basket_return,
                past_4h_return=past_4h_ret,
            )
        )

    return samples
