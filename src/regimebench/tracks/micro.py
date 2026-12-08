"""Intraday & Microstructure track sample builder (`5m`, `30m`, `1h`)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from regimebench.collectors.hyperliquid import FundingPoint
from regimebench.collectors.macro_calendar import (
    classify_us_equity_session,
    get_imminent_macro_events,
)
from regimebench.deidentify import deidentify_packet
from regimebench.schemas import MarketPacket, ScalarValue, SignalItem
from regimebench.taxonomy import (
    ForwardPhysicsWindow,
    Horizon,
    HourlyBar,
    PhysicsSnapshot,
    RegimeState,
    TaxonomyThresholds,
    compute_causal_thresholds,
    compute_physics_from_subbars,
    label_forward_regime,
)
from regimebench.tracks.base import (
    BuiltWindowSample,
    TrackSpec,
    _basket_log_ret,
    _rolling_z,
    _utc_session_bucket,
)
from regimebench.tracks.crypto_24x7 import _dvol_stats

DEFAULT_MICRO_THRESHOLDS: dict[Horizon, TaxonomyThresholds] = {
    "5m": TaxonomyThresholds(trailing_window=144, min_samples=30, min_move_cost_multiple=0.75),
    "30m": TaxonomyThresholds(trailing_window=144, min_samples=30, min_move_cost_multiple=1.25),
    "1h": TaxonomyThresholds(trailing_window=120, min_samples=24, min_move_cost_multiple=1.75),
}

_FOUR_LN_2 = 4.0 * math.log(2.0)


def _horizon_minutes(horizon: Horizon) -> int:
    return {"5m": 5, "30m": 30, "1h": 60, "4h": 240, "24h": 1440}[horizon]


def _parkinson_vol(
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    symbols: Sequence[str],
    start_idx: int,
    end_idx: int,
) -> float:
    tot = 0.0
    cnt = 0
    for idx in range(max(0, start_idx), min(len(aligned_bars[symbols[0]]), end_idx + 1)):
        for sym in symbols:
            b = aligned_bars[sym][idx]
            if b.high > 0.0 and b.low > 0.0 and b.high >= b.low:
                hl = math.log(b.high / b.low)
                tot += (hl * hl) / _FOUR_LN_2
                cnt += 1
    if cnt == 0:
        return 1e-4
    return max(1e-5, math.sqrt(max(0.0, tot / cnt)))


def build_intraday_track_samples(
    spec: TrackSpec,
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    funding_by_sym: Mapping[str, Mapping[int, FundingPoint]],
    *,
    horizon: Horizon,
    bar_interval_ms: int,
    window_steps: int,
    step_bars: int,
    sigma_lookback_steps: int,
    warmup_windows: int,
    thresholds_cfg: TaxonomyThresholds | None = None,
    dvol_btc: Mapping[int, float] | None = None,
    dvol_eth: Mapping[int, float] | None = None,
) -> list[BuiltWindowSample]:
    """Construct causal de-identified intraday/micro samples over `1m` or `5m` bars."""
    symbols = tuple(sorted(aligned_bars.keys()))
    total_bars = len(aligned_bars[symbols[0]])
    cfg = thresholds_cfg if thresholds_cfg is not None else DEFAULT_MICRO_THRESHOLDS[horizon]
    h_minutes = _horizon_minutes(horizon)
    start_bar = max(sigma_lookback_steps + 1, window_steps + 2)

    bar_indices: list[int] = []
    snapshots: list[PhysicsSnapshot] = []
    forwards: list[ForwardPhysicsWindow] = []

    stride_ms = step_bars * bar_interval_ms
    for idx in range(start_bar, total_bars - window_steps):
        ts_ms = aligned_bars[symbols[0]][idx].ts_ms
        if ts_ms % stride_ms != 0:
            continue
        pair = compute_physics_from_subbars(
            aligned_bars,
            bar_index=idx,
            window_steps=window_steps,
            round_trip_cost_bps=spec.round_trip_cost_bps,
            sigma_lookback_steps=sigma_lookback_steps,
            horizon_minutes=h_minutes,
        )
        if pair is None:
            continue
        bar_indices.append(idx)
        snapshots.append(pair[0])
        forwards.append(pair[1])

    if not bar_indices:
        return []

    thresholds = compute_causal_thresholds(snapshots, cfg)
    raw_labels = [
        label_forward_regime(th, fw, cfg) for th, fw in zip(thresholds, forwards, strict=True)
    ]

    transitions: list[bool | None] = [None] * len(raw_labels)
    prev_ready: RegimeState | None = None
    for i, lbl in enumerate(raw_labels):
        if lbl.ready and lbl.state is not None:
            transitions[i] = False if prev_ready is None else (lbl.state != prev_ready)
            prev_ready = lbl.state

    vols_h = [s.realized_vol for s in snapshots]
    disps_h = [s.dispersion for s in snapshots]
    funding_means: list[float] = []
    vol_ratios: list[float] = []
    ofi_raw_series: list[float] = []
    amihud_raw_series: list[float] = []
    step_ms_per_bar = float(bar_interval_ms)

    long_vol_lookback = max(window_steps * 6, sigma_lookback_steps)
    for bar_idx in bar_indices:
        ts_ms = aligned_bars[symbols[0]][bar_idx].ts_ms
        hour_ts = (ts_ms // 3_600_000) * 3_600_000
        f_vals = [
            funding_by_sym.get(sym, {}).get(hour_ts, FundingPoint(hour_ts, 0.0, 0.0)).funding_rate
            for sym in symbols
        ]
        funding_means.append((sum(f_vals) / len(f_vals)) * 10_000.0)

        v_short = sum(
            sum(aligned_bars[sym][j].volume for j in range(bar_idx - window_steps + 1, bar_idx + 1))
            for sym in symbols
        )
        lb_start = max(0, bar_idx - long_vol_lookback + 1)
        n_win_lb = max(1.0, (bar_idx - lb_start + 1) / float(window_steps))
        v_long_avg = (
            sum(
                sum(aligned_bars[sym][j].volume for j in range(lb_start, bar_idx + 1))
                for sym in symbols
            )
            / n_win_lb
        )
        vol_ratio = v_short / max(1e-9, v_long_avg)
        vol_ratios.append(vol_ratio)

        # Signed Close Location Value * volume as causal OFI proxy across basket
        ofi_sum = 0.0
        amihud_sum = 0.0
        for j in range(bar_idx - window_steps + 1, bar_idx + 1):
            for sym in symbols:
                b = aligned_bars[sym][j]
                prev_c = aligned_bars[sym][j - 1].close
                hl_span = max(1e-9, b.high - b.low)
                clv = ((b.close - b.low) - (b.high - b.close)) / hl_span
                ofi_sum += clv * math.log1p(max(0.0, b.volume))
                ret_abs = abs(math.log(max(1e-12, b.close) / max(1e-12, prev_c)))
                amihud_sum += ret_abs / max(0.05, math.log1p(max(0.0, b.volume)))
        norm_denom = float(window_steps * len(symbols))
        ofi_raw_series.append(ofi_sum / norm_denom)
        amihud_raw_series.append((amihud_sum / norm_denom) * 10_000.0)

    btc_sorted = sorted(dvol_btc.items()) if dvol_btc else []
    eth_sorted = sorted(dvol_eth.items()) if dvol_eth else []
    settled_lag = max(1, math.ceil(window_steps / max(1, step_bars)))
    samples: list[BuiltWindowSample] = []

    for step_i, bar_idx in enumerate(bar_indices):
        lbl = raw_labels[step_i]
        trans = transitions[step_i]
        if step_i < warmup_windows or not lbl.ready or lbl.state is None or trans is None:
            continue

        snap = snapshots[step_i]
        fwd = forwards[step_i]
        ts_ms = snap.ts_ms
        as_of_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)

        rv_z = _rolling_z(vols_h, step_i, window=max(30, cfg.trailing_window))
        disp_z = _rolling_z(disps_h, step_i, window=max(30, cfg.trailing_window))
        fund_z = _rolling_z(funding_means, step_i, window=max(30, cfg.trailing_window))
        ofi_proxy_z = _rolling_z(ofi_raw_series, step_i, window=max(30, cfg.trailing_window))
        amihud_illiq_z = _rolling_z(amihud_raw_series, step_i, window=max(30, cfg.trailing_window))

        pk_short = _parkinson_vol(aligned_bars, symbols, bar_idx - window_steps + 1, bar_idx)
        pk_long = _parkinson_vol(aligned_bars, symbols, bar_idx - sigma_lookback_steps + 1, bar_idx)
        parkinson_vol_ratio = min(5.0, max(0.05, pk_short / max(1e-6, pk_long)))

        past_abs_max = 0.0
        jump_hits = 0
        bar_range_bps_sum = 0.0
        for h in range(bar_idx - window_steps + 1, bar_idx + 1):
            mean_step = sum(
                math.log(
                    max(1e-12, aligned_bars[sym][h].close)
                    / max(1e-12, aligned_bars[sym][h - 1].close)
                )
                for sym in symbols
            ) / len(symbols)
            if abs(mean_step) >= 2.0 * snap.step_return_sigma:
                jump_hits += 1
            past_abs_max = max(past_abs_max, abs(mean_step))
            bar_range_bps_sum += sum(
                (
                    (aligned_bars[sym][h].high - aligned_bars[sym][h].low)
                    / max(1e-9, aligned_bars[sym][h].close)
                )
                * 10_000.0
                for sym in symbols
            ) / len(symbols)

        max_ret_sigma = min(10.0, past_abs_max / max(1e-6, snap.step_return_sigma))
        micro_jump_rate = jump_hits / float(window_steps)
        spread_proxy_bps = max(0.1, (bar_range_bps_sum / float(window_steps)) * 0.25)
        toxicity_score = min(
            1.0,
            max(
                0.0,
                0.35 * min(3.0, abs(ofi_proxy_z)) / 3.0
                + 0.35 * min(3.0, max(0.0, amihud_illiq_z)) / 3.0
                + 0.30 * min(1.0, micro_jump_rate * 2.5),
            ),
        )

        # Past multi-bar range and directional return context
        past_range_bps = sum(
            (
                (
                    max(
                        aligned_bars[sym][j].high
                        for j in range(bar_idx - window_steps + 1, bar_idx + 1)
                    )
                    - min(
                        aligned_bars[sym][j].low
                        for j in range(bar_idx - window_steps + 1, bar_idx + 1)
                    )
                )
                / max(1e-9, aligned_bars[sym][bar_idx].close)
            )
            * 10_000.0
            for sym in symbols
        ) / len(symbols)
        range_cost_ratio = min(50.0, past_range_bps / max(0.5, spec.round_trip_cost_bps))
        past_win_ret = _basket_log_ret(aligned_bars, symbols, bar_idx, window_steps)
        lookback_long = min(bar_idx - 1, max(window_steps * 4, round(3_600_000 / step_ms_per_bar)))
        past_long_ret = _basket_log_ret(aligned_bars, symbols, bar_idx, lookback_long)

        long_sq = 0.0
        cnt_lb = 0
        for h in range(bar_idx - sigma_lookback_steps + 1, bar_idx + 1):
            mean_step = sum(
                math.log(
                    max(1e-12, aligned_bars[sym][h].close)
                    / max(1e-12, aligned_bars[sym][h - 1].close)
                )
                for sym in symbols
            ) / len(symbols)
            long_sq += mean_step * mean_step
            cnt_lb += 1
        long_rv = math.sqrt(max(1e-12, long_sq / max(1, cnt_lb)))
        rv_ratio_short_long = min(5.0, max(0.05, snap.realized_vol / max(1e-6, long_rv)))

        asset_win_rets = [
            math.log(
                max(1e-12, aligned_bars[sym][bar_idx].close)
                / max(1e-12, aligned_bars[sym][bar_idx - window_steps].close)
            )
            * 10_000.0
            for sym in symbols
        ]
        cs_spread_bps = max(asset_win_rets) - min(asset_win_rets) if asset_win_rets else 0.0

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

        micro: dict[str, ScalarValue] = {
            "rv_z": round(rv_z, 4),
            "rv_ratio_short_long": round(rv_ratio_short_long, 4),
            "step_vol_bps": round(snap.step_return_sigma * 10_000.0, 3),
            "max_ret_sigma": round(max_ret_sigma, 4),
            "path_efficiency": round(snap.path_efficiency, 4),
            "disp_z": round(disp_z, 4),
            "sync": round(snap.sync, 4),
            "range_cost_ratio": round(range_cost_ratio, 4),
            "past_4h_ret_bps": round(past_win_ret * 10_000.0, 2),
            "past_window_ret_bps": round(past_win_ret * 10_000.0, 2),
            "past_24h_ret_bps": round(past_long_ret * 10_000.0, 2),
            "cs_spread_bps": round(cs_spread_bps, 2),
            "volume_ratio": round(min(10.0, vol_ratios[step_i]), 4),
            "event_jump": max_ret_sigma >= 2.5,
            "prev_settled_state": prev_state,
            "prev_state_dwell": dwell,
            "ofi_proxy_z": round(ofi_proxy_z, 4),
            "parkinson_vol_ratio": round(parkinson_vol_ratio, 4),
            "amihud_illiq_z": round(amihud_illiq_z, 4),
            "micro_jump_rate": round(micro_jump_rate, 4),
            "spread_proxy_bps": round(spread_proxy_bps, 4),
            "toxicity_score": round(toxicity_score, 4),
            "horizon_minutes": h_minutes,
        }

        exo: dict[str, ScalarValue] = {
            "funding_mean_bps": round(funding_means[step_i], 4),
            "funding_z": round(fund_z, 4),
            "round_trip_cost_bps": spec.round_trip_cost_bps,
        }
        events: list[SignalItem] = [
            SignalItem.build(
                signal_id="market_state_summary",
                source=f"{spec.track_id}_micro_aggregator",
                published_utc=as_of_utc,
                ingested_utc=as_of_utc,
                summary=(
                    f"Intraday {horizon} physics shows rv_z={rv_z:.2f}, toxicity={toxicity_score:.2f}, "
                    f"ofi_z={ofi_proxy_z:.2f}, prev_settled={prev_state}."
                ),
                payload={
                    "rv_z": round(rv_z, 3),
                    "toxicity_score": round(toxicity_score, 3),
                },
            )
        ]

        session_bucket = _utc_session_bucket(as_of_utc)
        if spec.uses_us_sessions:
            ctx = classify_us_equity_session(as_of_utc)
            session_bucket = ctx.session_bucket
            exo["session_bucket"] = ctx.session_bucket
            exo["session_rth"] = ctx.session_rth
            exo["session_weekend"] = ctx.session_weekend
            exo["session_macro_830"] = ctx.session_macro_830
            exo["hours_to_us_open"] = ctx.hours_to_us_open
            exo["hours_to_macro_event"] = ctx.hours_to_macro_event
            exo["imminent_macro_4h"] = ctx.imminent_macro_4h
            exo["imminent_macro_24h"] = ctx.imminent_macro_24h
            if ctx.session_weekend:
                events.append(
                    SignalItem.build(
                        signal_id="us_underlying_closed",
                        source="equity_session_calendar",
                        published_utc=as_of_utc,
                        ingested_utc=as_of_utc,
                        summary="Primary US cash equity venues closed; thinner on-chain depth expected.",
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
                        summary="Intraday window intersects US 08:30 ET macro / cash equity open repricing.",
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
        else:
            exo["session_bucket"] = session_bucket
            exo["session_rth"] = False
            exo["session_weekend"] = as_of_utc.weekday() >= 5
            exo["session_macro_830"] = False
            if btc_sorted:
                b_i = next(
                    (i for i in range(len(btc_sorted) - 1, -1, -1) if btc_sorted[i][0] <= ts_ms),
                    None,
                )
                if b_i is not None:
                    b_val, b_z, b_chg = _dvol_stats(btc_sorted, ts_ms, b_i)
                    exo["dvol_c1_z"] = round(b_z, 4)
                    exo["dvol_c1_24h_chg"] = round(b_chg, 3)
                    rv_ann = (
                        snap.step_return_sigma
                        * math.sqrt((365.0 * 24.0 * 3_600_000) / step_ms_per_bar)
                        * 100.0
                    )
                    exo["iv_rv_ratio"] = round(min(5.0, b_val / max(1.0, rv_ann)), 4)
            if eth_sorted:
                e_i = next(
                    (i for i in range(len(eth_sorted) - 1, -1, -1) if eth_sorted[i][0] <= ts_ms),
                    None,
                )
                if e_i is not None:
                    _, e_z, _ = _dvol_stats(eth_sorted, ts_ms, e_i)
                    exo["dvol_c2_z"] = round(e_z, 4)
            if abs(fund_z) >= 2.0:
                events.append(
                    SignalItem.build(
                        signal_id="perp_funding_extreme",
                        source="perp_microstructure",
                        published_utc=as_of_utc,
                        ingested_utc=as_of_utc,
                        summary=f"Perpetual funding crowding detected (funding_z={fund_z:.2f}).",
                        payload={"funding_z": round(fund_z, 3)},
                    )
                )

        if max_ret_sigma >= 2.5 or rv_z >= 2.0:
            events.append(
                SignalItem.build(
                    signal_id="vol_jump_alert",
                    source="microstructure_monitor",
                    published_utc=as_of_utc,
                    ingested_utc=as_of_utc,
                    summary=f"Intraday volatility spike: rv_z={rv_z:.2f}, max_ret_sigma={max_ret_sigma:.2f}.",
                    payload={"rv_z": round(rv_z, 3), "max_ret_sigma": round(max_ret_sigma, 3)},
                )
            )
        if toxicity_score >= 0.70 or amihud_illiq_z >= 2.0:
            events.append(
                SignalItem.build(
                    signal_id="micro_toxicity_spike",
                    source="microstructure_monitor",
                    published_utc=as_of_utc,
                    ingested_utc=as_of_utc,
                    summary=(
                        f"Orderflow toxicity/illiquidity surge: toxicity_score={toxicity_score:.2f}, "
                        f"amihud_illiq_z={amihud_illiq_z:.2f}."
                    ),
                    payload={
                        "toxicity_score": round(toxicity_score, 3),
                        "amihud_illiq_z": round(amihud_illiq_z, 3),
                    },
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
                past_4h_return=past_win_ret,
            )
        )

    return samples
