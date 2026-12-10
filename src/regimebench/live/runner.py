"""Live packet snapshotter, pre-close committer, and deterministic post-horizon settler."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from regimebench.collectors.deribit import fetch_deribit_dvol
from regimebench.collectors.hyperliquid import (
    DEFAULT_COMMODITY_FX_SYMBOLS,
    DEFAULT_CRYPTO_SYMBOLS,
    DEFAULT_TOKENIZED_STOCK_SYMBOLS,
    HyperliquidCollector,
    align_multi_asset_bars,
)
from regimebench.collectors.macro_calendar import (
    classify_us_equity_session,
    get_imminent_macro_events,
)
from regimebench.harnesses.starter_harness import extract_stage1_evidence
from regimebench.live.ledger import (
    LiveCommitment,
    LivePacketRecord,
    LiveSettlementRecord,
    compute_forecast_digest,
)
from regimebench.schemas import (
    Horizon,
    MarketPacket,
    RegimeForecast,
    ScalarValue,
    SignalItem,
    TrackId,
    canonical_sha256,
)
from regimebench.taxonomy import (
    HORIZON_TO_HOURS,
    HORIZON_TO_MINUTES,
    CausalThresholdPoint,
    HourlyBar,
    PhysicsSnapshot,
    TaxonomyThresholds,
    compute_causal_thresholds,
    compute_physics_from_bars,
    compute_physics_from_subbars,
    label_forward_regime,
)
from regimebench.tracks.micro import DEFAULT_MICRO_THRESHOLDS

_LOG = logging.getLogger(__name__)


def _track_symbols(track_id: TrackId) -> tuple[str, ...]:
    if track_id == "crypto-24x7":
        return DEFAULT_CRYPTO_SYMBOLS
    if track_id == "commodities-fx":
        return DEFAULT_COMMODITY_FX_SYMBOLS
    return DEFAULT_TOKENIZED_STOCK_SYMBOLS


def _track_cost_bps(track_id: TrackId) -> float:
    return 4.0 if track_id == "crypto-24x7" else 6.0


def _snap_to_4h_boundary(dt: datetime) -> datetime:
    utc = dt.astimezone(UTC)
    floored_hour = (utc.hour // 4) * 4
    return utc.replace(hour=floored_hour, minute=0, second=0, microsecond=0)


def _snap_to_1h_boundary(dt: datetime) -> datetime:
    return dt.astimezone(UTC).replace(minute=0, second=0, microsecond=0)


def _build_past_snapshot_series(
    *,
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    symbols: Sequence[str],
    min_start: int,
    step_window_bars: int,
    step_modulo_ms: int,
    sigma_lookback_bars: int,
) -> tuple[list[PhysicsSnapshot], list[int]]:
    """Build causal trailing `PhysicsSnapshot` series without looking past `idx`."""
    total_bars = len(aligned_bars[symbols[0]])
    snaps: list[PhysicsSnapshot] = []
    step_bar_indices: list[int] = []
    for idx in range(min_start, total_bars):
        ts_ms = aligned_bars[symbols[0]][idx].ts_ms
        if ts_ms % step_modulo_ms != 0:
            continue
        past_rets: list[list[float]] = []
        for sym in symbols:
            bars = aligned_bars[sym]
            rs = [
                math.log(max(1e-12, bars[j].close) / max(1e-12, bars[j - 1].close))
                for j in range(idx - step_window_bars + 1, idx + 1)
            ]
            past_rets.append(rs)

        basket_rets = [
            sum(past_rets[a][h] for a in range(len(symbols))) / len(symbols)
            for h in range(step_window_bars)
        ]
        vol = math.sqrt(sum(r * r for r in basket_rets) / step_window_bars)
        net_r = sum(basket_rets)
        sum_abs = sum(abs(r) for r in basket_rets)
        er = min(1.0, max(0.0, abs(net_r) / sum_abs)) if sum_abs > 1e-12 else 0.0

        disps: list[float] = []
        syncs: list[float] = []
        for h in range(step_window_bars):
            cross = [past_rets[a][h] for a in range(len(symbols))]
            m_r = sum(cross) / len(cross)
            disps.append(math.sqrt(max(0.0, sum((r - m_r) ** 2 for r in cross) / len(cross))))
            pos_c = sum(1 for r in cross if r > 1e-12)
            neg_c = sum(1 for r in cross if r < -1e-12)
            syncs.append(max(pos_c, neg_c) / len(cross) if (pos_c + neg_c) > 0 else 0.5)

        sigma_start = max(1, idx - sigma_lookback_bars + 1)
        b_hist = [
            sum(
                math.log(
                    max(1e-12, aligned_bars[sym][j].close)
                    / max(1e-12, aligned_bars[sym][j - 1].close)
                )
                for sym in symbols
            )
            / len(symbols)
            for j in range(sigma_start, idx + 1)
        ]
        m_b = sum(b_hist) / len(b_hist)
        step_sigma = max(
            1e-4, math.sqrt(max(0.0, sum((x - m_b) ** 2 for x in b_hist) / len(b_hist)))
        )

        snaps.append(
            PhysicsSnapshot(
                ts_ms=ts_ms,
                realized_vol=vol,
                step_return_sigma=step_sigma,
                path_efficiency=er,
                dispersion=sum(disps) / len(disps),
                sync=sum(syncs) / len(syncs),
                usable=True,
            )
        )
        step_bar_indices.append(idx)
    return snaps, step_bar_indices


def _enrich_live_exogenous_and_events(
    *,
    track_id: TrackId,
    horizon: Horizon,
    as_of_utc: datetime,
    rv_z: float,
    disp_z: float,
    cost_bps: float,
    dvol_btc: Mapping[int, float] | None,
    latest_ts_ms: int,
) -> tuple[dict[str, ScalarValue], list[SignalItem], str]:
    exo: dict[str, ScalarValue] = {"round_trip_cost_bps": cost_bps}
    events: list[SignalItem] = [
        SignalItem.build(
            signal_id="market_state_summary",
            source=f"{track_id}_live_snapshot",
            published_utc=as_of_utc,
            ingested_utc=as_of_utc,
            summary=f"Live {track_id} {horizon} state snapshot: rv_z={rv_z:.2f}, disp_z={disp_z:.2f}.",
            payload={"rv_z": round(rv_z, 3), "disp_z": round(disp_z, 3)},
        )
    ]

    session_bucket: str
    if track_id in ("tokenized-stocks", "commodities-fx"):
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
        imminent = get_imminent_macro_events(as_of_utc, within_hours=24.0)
        if imminent:
            ev, dh = imminent[0]
            events.append(
                SignalItem.build(
                    signal_id="scheduled_macro_catalyst",
                    source="macro_release_calendar",
                    published_utc=as_of_utc,
                    ingested_utc=as_of_utc,
                    summary=f"{ev.title} Scheduled in {dh:.1f} hours.",
                    payload={"hours_to_release": round(dh, 2)},
                )
            )
    else:
        h = as_of_utc.hour
        session_bucket = (
            "asia_session"
            if h < 7
            else ("europe_session" if h < 13 else ("us_hours" if h < 21 else "late_us_crossover"))
        )
        exo["session_bucket"] = session_bucket
        exo["session_rth"] = False
        exo["session_weekend"] = as_of_utc.weekday() >= 5
        exo["session_macro_830"] = False
        if dvol_btc:
            vals = [v for ts, v in sorted(dvol_btc.items()) if ts <= latest_ts_ms][-180:]
            if vals:
                m_dv = sum(vals) / len(vals)
                s_dv = math.sqrt(max(0.0, sum((x - m_dv) ** 2 for x in vals) / len(vals)))
                exo["dvol_c1_z"] = round((vals[-1] - m_dv) / s_dv, 4) if s_dv > 1e-6 else 0.0
    return exo, events, session_bucket


def _finalize_live_packet_and_threshold(
    *,
    track_id: TrackId,
    horizon: Horizon,
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    snaps: Sequence[PhysicsSnapshot],
    step_bar_indices: Sequence[int],
    cfg: TaxonomyThresholds,
    ret_4h_bars: int,
    dvol_btc: Mapping[int, float] | None,
) -> tuple[MarketPacket, CausalThresholdPoint, str, float]:
    symbols = sorted(aligned_bars.keys())
    thresholds = compute_causal_thresholds(snaps, cfg)
    latest_thresh = thresholds[-1]
    latest_snap = snaps[-1]
    latest_idx = step_bar_indices[-1]
    as_of_utc = datetime.fromtimestamp(latest_snap.ts_ms / 1000.0, tz=UTC)

    past_vols = [s.realized_vol for s in snaps[-180:]]
    mv = sum(past_vols) / len(past_vols)
    sv = math.sqrt(max(0.0, sum((x - mv) ** 2 for x in past_vols) / len(past_vols)))
    rv_z = max(-6.0, min(6.0, (latest_snap.realized_vol - mv) / sv)) if sv > 1e-12 else 0.0

    past_disps = [s.dispersion for s in snaps[-180:]]
    md = sum(past_disps) / len(past_disps)
    sd = math.sqrt(max(0.0, sum((x - md) ** 2 for x in past_disps) / len(past_disps)))
    disp_z = max(-6.0, min(6.0, (latest_snap.dispersion - md) / sd)) if sd > 1e-12 else 0.0

    past_4h_ret = sum(
        math.log(
            max(1e-12, aligned_bars[sym][latest_idx].close)
            / max(1e-12, aligned_bars[sym][latest_idx - ret_4h_bars].close)
        )
        for sym in symbols
    ) / len(symbols)

    cost_bps = _track_cost_bps(track_id)
    micro: dict[str, ScalarValue] = {
        "rv_z": round(rv_z, 4),
        "step_vol_bps": round(latest_snap.step_return_sigma * 10_000.0, 3),
        "path_efficiency": round(latest_snap.path_efficiency, 4),
        "disp_z": round(disp_z, 4),
        "sync": round(latest_snap.sync, 4),
        "past_4h_ret_bps": round(past_4h_ret * 10_000.0, 2),
        "event_jump": False,
        "prev_settled_state": "RANGE_ACTIVE",
    }
    exo, events, session_bucket = _enrich_live_exogenous_and_events(
        track_id=track_id,
        horizon=horizon,
        as_of_utc=as_of_utc,
        rv_z=rv_z,
        disp_z=disp_z,
        cost_bps=cost_bps,
        dvol_btc=dvol_btc,
        latest_ts_ms=latest_snap.ts_ms,
    )
    pkt = MarketPacket.build(
        track_id=track_id,
        as_of_utc=as_of_utc,
        horizon=horizon,
        universe=tuple(symbols),
        market_microstructure=micro,
        structured_exogenous=exo,
        semantic_events=tuple(events),
        is_deidentified=False,
    )
    return pkt, latest_thresh, session_bucket, past_4h_ret


def _build_live_past_packet_and_threshold(
    *,
    track_id: TrackId,
    horizon: Horizon,
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    dvol_btc: Mapping[int, float] | None = None,
) -> tuple[MarketPacket, CausalThresholdPoint, str, float]:
    """Construct the latest strictly causal live `4h`/`24h` packet over `1h` bars."""
    if horizon == "1h":
        return _build_live_1h_packet_and_threshold(
            track_id=track_id,
            aligned_5m_bars=aligned_bars,
            dvol_btc=dvol_btc,
        )
    symbols = sorted(aligned_bars.keys())
    horizon_h = HORIZON_TO_HOURS[horizon]
    cfg = TaxonomyThresholds()
    snaps, step_bar_indices = _build_past_snapshot_series(
        aligned_bars=aligned_bars,
        symbols=symbols,
        min_start=max(168, horizon_h + 1),
        step_window_bars=horizon_h,
        step_modulo_ms=4 * 3_600_000,
        sigma_lookback_bars=168,
    )
    if len(snaps) < cfg.min_samples:
        raise ValueError(
            f"insufficient live trailing history ({len(snaps)} steps) for {track_id}/{horizon}"
        )
    return _finalize_live_packet_and_threshold(
        track_id=track_id,
        horizon=horizon,
        aligned_bars=aligned_bars,
        snaps=snaps,
        step_bar_indices=step_bar_indices,
        cfg=cfg,
        ret_4h_bars=4,
        dvol_btc=dvol_btc,
    )


def _build_live_1h_packet_and_threshold(
    *,
    track_id: TrackId,
    aligned_5m_bars: Mapping[str, Sequence[HourlyBar]],
    dvol_btc: Mapping[int, float] | None = None,
) -> tuple[MarketPacket, CausalThresholdPoint, str, float]:
    """Construct the latest strictly causal live `1h` packet over `5m` bars."""
    symbols = sorted(aligned_5m_bars.keys())
    cfg = DEFAULT_MICRO_THRESHOLDS["1h"]
    snaps, step_bar_indices = _build_past_snapshot_series(
        aligned_bars=aligned_5m_bars,
        symbols=symbols,
        min_start=121,
        step_window_bars=12,
        step_modulo_ms=3_600_000,
        sigma_lookback_bars=120,
    )
    if len(snaps) < cfg.min_samples:
        raise ValueError(
            f"insufficient live 5m trailing history ({len(snaps)} steps) for {track_id}/1h"
        )
    return _finalize_live_packet_and_threshold(
        track_id=track_id,
        horizon="1h",
        aligned_bars=aligned_5m_bars,
        snaps=snaps,
        step_bar_indices=step_bar_indices,
        cfg=cfg,
        ret_4h_bars=48,
        dvol_btc=dvol_btc,
    )


def commit_forecast_to_live_dir(
    *,
    live_dir: Path,
    submission_id: str,
    packet_record: LivePacketRecord,
    forecast: RegimeForecast,
    committed_at_utc: datetime | None = None,
) -> LiveCommitment:
    """Write a timestamped pre-close commitment JSON for a live packet."""
    ts_commit = committed_at_utc or datetime.now(tz=UTC)
    digest = compute_forecast_digest(forecast)
    cid = canonical_sha256(
        {
            "submission_id": submission_id,
            "packet_id": packet_record.packet_id,
            "forecast_sha256": digest,
        }
    )[:24]
    commit = LiveCommitment(
        commit_id=cid,
        submission_id=submission_id,
        packet_id=packet_record.packet_id,
        track_id=packet_record.track_id,
        horizon=packet_record.horizon,
        as_of_utc=packet_record.as_of_utc,
        committed_at_utc=ts_commit,
        forecast_sha256=digest,
        revealed_forecast=forecast,
    )
    c_dir = live_dir / "commitments" / submission_id
    c_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{packet_record.track_id}_{packet_record.horizon}_{packet_record.as_of_utc.strftime('%Y%m%dT%H%MZ')}.json"
    (c_dir / fname).write_text(commit.model_dump_json(indent=2), encoding="utf-8")
    return commit


def run_live_snapshot(
    *,
    live_dir: Path,
    tracks: tuple[TrackId, ...] = ("crypto-24x7", "tokenized-stocks", "commodities-fx"),
    horizons: tuple[Horizon, ...] = ("1h", "4h", "24h"),
    lookback_days: int = 45,
    lookback_days_1h: int = 14,
    cache_dir: Path | None = None,
    auto_commit_open_baselines: bool = True,
    replay_corpus_dir: Path | None = Path("datasets/replay-v1"),
    micro_corpus_dir: Path | None = Path("datasets/replay-micro-v1"),
) -> list[LivePacketRecord]:
    """Snapshot the latest closed 1h/4h UTC boundaries across live tracks & horizons."""
    now_utc = datetime.now(tz=UTC)
    snapped_4h = _snap_to_4h_boundary(now_utc - timedelta(hours=1))
    end_ms_4h = int(snapped_4h.timestamp() * 1000)
    start_ms_4h = end_ms_4h - lookback_days * 24 * 3_600_000

    snapped_1h = _snap_to_1h_boundary(now_utc - timedelta(minutes=10))
    end_ms_1h = int(snapped_1h.timestamp() * 1000)
    start_ms_1h = end_ms_1h - lookback_days_1h * 24 * 3_600_000

    collector = HyperliquidCollector(cache_dir=cache_dir)
    packets_dir = live_dir / "packets"
    packets_dir.mkdir(parents=True, exist_ok=True)

    dvol_btc = fetch_deribit_dvol(
        "BTC",
        start_ms=min(start_ms_4h, start_ms_1h),
        end_ms=max(end_ms_4h, end_ms_1h),
        cache_dir=cache_dir,
    )
    emitted: list[LivePacketRecord] = []

    from regimebench.baselines.climatology import SessionClimatologyBaseline
    from regimebench.baselines.ewma_markov import EwmaMarkovBaseline
    from regimebench.baselines.gbdt import WalkForwardGBDTBaseline
    from regimebench.baselines.micro_baselines import HawkesMicrostructureBaseline
    from regimebench.corpus import load_sealed_corpus
    from regimebench.harnesses.starter_harness import _stage2_deterministic_synthesis

    replay_corpus = None
    micro_corpus = None
    if auto_commit_open_baselines:
        if replay_corpus_dir is not None and (replay_corpus_dir / "manifest.json").exists():
            replay_corpus = load_sealed_corpus(replay_corpus_dir, verify_hashes=False)
        if micro_corpus_dir is not None and (micro_corpus_dir / "manifest.json").exists():
            micro_corpus = load_sealed_corpus(micro_corpus_dir, verify_hashes=False)

    need_1h = "1h" in horizons
    need_swing = any(h in ("4h", "24h") for h in horizons)

    for tr in tracks:
        syms = _track_symbols(tr)
        aligned_1h_bars: dict[str, tuple[HourlyBar, ...]] | None = None
        aligned_5m_bars: dict[str, tuple[HourlyBar, ...]] | None = None

        if need_swing:
            raw_1h = {
                s: collector.fetch_hourly_candles(
                    s, start_ms=start_ms_4h, end_ms=end_ms_4h, use_cache=False
                )
                for s in syms
            }
            try:
                aligned_1h_bars, _ = align_multi_asset_bars(
                    raw_1h, bar_interval_ms=3_600_000, fill_forward_max_gap_bars=3
                )
            except ValueError as exc:
                _LOG.warning("Skipping swing snapshot for track %s: %s", tr, exc)
                aligned_1h_bars = None
        if need_1h:
            raw_5m = {
                s: collector.fetch_candles(
                    s, interval="5m", start_ms=start_ms_1h, end_ms=end_ms_1h, use_cache=False
                )
                for s in syms
            }
            try:
                aligned_5m_bars, _ = align_multi_asset_bars(
                    raw_5m, bar_interval_ms=300_000, fill_forward_max_gap_bars=3
                )
            except ValueError as exc:
                _LOG.warning("Skipping 1h snapshot for track %s: %s", tr, exc)
                aligned_5m_bars = None

        for hz in horizons:
            if hz == "1h":
                if aligned_5m_bars is None:
                    continue
                pkt, th, sess_b, p4_ret = _build_live_1h_packet_and_threshold(
                    track_id=tr,
                    aligned_5m_bars=aligned_5m_bars,
                    dvol_btc=dvol_btc if tr == "crypto-24x7" else None,
                )
            else:
                if aligned_1h_bars is None:
                    continue
                pkt, th, sess_b, p4_ret = _build_live_past_packet_and_threshold(
                    track_id=tr,
                    horizon=hz,
                    aligned_bars=aligned_1h_bars,
                    dvol_btc=dvol_btc if tr == "crypto-24x7" else None,
                )
            assert th.q_vol_stress is not None
            assert th.q_vol_quiet is not None
            assert th.q_disp_high is not None
            assert th.q_sync_low is not None
            assert th.q_er_high is not None
            assert th.step_return_sigma is not None

            rec = LivePacketRecord(
                packet_id=pkt.packet_id,
                track_id=tr,
                horizon=hz,
                as_of_utc=pkt.as_of_utc,
                settles_after_utc=pkt.as_of_utc + timedelta(minutes=HORIZON_TO_MINUTES[hz]),
                session_bucket=sess_b,
                packet=pkt,
                thresholds_snapshot={
                    "q_vol_stress": th.q_vol_stress,
                    "q_vol_quiet": th.q_vol_quiet,
                    "q_disp_high": th.q_disp_high,
                    "q_sync_low": th.q_sync_low,
                    "q_er_high": th.q_er_high,
                    "step_return_sigma": th.step_return_sigma,
                },
                past_4h_return=p4_ret,
                packet_sha256=pkt.packet_id,
            )
            out_path = packets_dir / f"{tr}_{hz}_{pkt.as_of_utc.strftime('%Y%m%dT%H%MZ')}.json"
            out_path.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
            emitted.append(rec)

            if auto_commit_open_baselines:
                ev = extract_stage1_evidence(pkt)
                fc = _stage2_deterministic_synthesis(pkt, ev, 0.25)
                commit_time = min(now_utc, pkt.as_of_utc + timedelta(minutes=5))
                commit_forecast_to_live_dir(
                    live_dir=live_dir,
                    submission_id="starter_harness_deterministic",
                    packet_record=rec,
                    forecast=fc,
                    committed_at_utc=commit_time,
                )
                hist_corpus = micro_corpus if hz == "1h" else replay_corpus
                if hist_corpus is not None:
                    hist_w = [
                        *hist_corpus.slice_windows(tr, hz, "train"),
                        *hist_corpus.slice_windows(tr, hz, "test"),
                    ]
                    if hist_w:
                        live_runners: list[tuple[str, object]] = [
                            ("session_climatology", SessionClimatologyBaseline()),
                            ("ewma_markov", EwmaMarkovBaseline()),
                            ("walkforward_gbdt", WalkForwardGBDTBaseline(backend="sklearn")),
                        ]
                        if hz == "1h":
                            live_runners.append(("hawkes_micro", HawkesMicrostructureBaseline()))
                        for sub_id, b_runner in live_runners:
                            _, cf_preds = b_runner.fit_and_predict(hist_w, (), cf_packets=[pkt])  # type: ignore[attr-defined]
                            if pkt.packet_id in cf_preds:
                                commit_forecast_to_live_dir(
                                    live_dir=live_dir,
                                    submission_id=sub_id,
                                    packet_record=rec,
                                    forecast=cf_preds[pkt.packet_id],
                                    committed_at_utc=commit_time,
                                )

    return emitted


def settle_packet_from_bars(
    *,
    pkt_rec: LivePacketRecord,
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    prev_settled_state: str | None = None,
    settled_at_utc: datetime | None = None,
) -> LiveSettlementRecord:
    """Deterministically settle one `LivePacketRecord` from aligned `5m` (`1h`) or `1h` bars."""
    symbols = sorted(aligned_bars.keys())
    ts_target = int(pkt_rec.as_of_utc.timestamp() * 1000)
    bar_idx = next(
        (i for i, b in enumerate(aligned_bars[symbols[0]]) if b.ts_ms == ts_target), None
    )
    if bar_idx is None:
        raise ValueError(f"decision timestamp {pkt_rec.as_of_utc.isoformat()} not found in bars")

    cost_bps = _track_cost_bps(pkt_rec.track_id)
    if pkt_rec.horizon == "1h":
        res = compute_physics_from_subbars(
            aligned_bars,
            bar_index=bar_idx,
            window_steps=12,
            round_trip_cost_bps=cost_bps,
            sigma_lookback_steps=120,
            horizon_minutes=60,
        )
        tcfg: TaxonomyThresholds | None = DEFAULT_MICRO_THRESHOLDS["1h"]
    else:
        h_hours = HORIZON_TO_HOURS[pkt_rec.horizon]
        res = compute_physics_from_bars(
            aligned_bars,
            bar_index=bar_idx,
            horizon_hours=h_hours,
            round_trip_cost_bps=cost_bps,
        )
        tcfg = None
    if res is None:
        raise ValueError(f"forward horizon incomplete for {pkt_rec.packet_id}")
    _, fwd = res

    snap_th = pkt_rec.thresholds_snapshot
    th = CausalThresholdPoint(
        ts_ms=ts_target,
        ready=True,
        q_vol_stress=snap_th["q_vol_stress"],
        q_vol_quiet=snap_th["q_vol_quiet"],
        q_disp_high=snap_th["q_disp_high"],
        q_sync_low=snap_th["q_sync_low"],
        q_er_high=snap_th["q_er_high"],
        step_return_sigma=snap_th["step_return_sigma"],
    )
    lbl = label_forward_regime(th, fwd, cfg=tcfg)
    if not lbl.ready or lbl.state is None:
        raise ValueError(f"settlement label failed for {pkt_rec.packet_id}: {lbl.reason}")

    trans = None if prev_settled_state is None else (lbl.state != prev_settled_state)
    ts_settle = settled_at_utc or datetime.now(tz=UTC)
    digest = canonical_sha256(
        {
            "packet_id": pkt_rec.packet_id,
            "state": lbl.state,
            "transition": trans,
            "fwd_ret": round(fwd.forward_basket_return, 10),
        }
    )
    return LiveSettlementRecord(
        packet_id=pkt_rec.packet_id,
        track_id=pkt_rec.track_id,
        horizon=pkt_rec.horizon,
        as_of_utc=pkt_rec.as_of_utc,
        settled_at_utc=ts_settle,
        ground_truth_state=lbl.state,
        transition_realized=trans,
        tail_shock_realized=bool(lbl.tail_shock_realized),
        forward_basket_return=fwd.forward_basket_return,
        reason=lbl.reason,
        settlement_sha256=digest,
    )


def build_live_summary(live_dir: Path) -> dict[str, object]:
    """Compile `live_summary.json` across settled live packets and verified commitments."""
    packets_dir = live_dir / "packets"
    settle_dir = live_dir / "settlements"
    commits_dir = live_dir / "commitments"

    packets: dict[str, LivePacketRecord] = {}
    if packets_dir.exists():
        for p in sorted(packets_dir.glob("*.json")):
            rec = LivePacketRecord.model_validate_json(p.read_text(encoding="utf-8"))
            packets[rec.packet_id] = rec

    settlements: dict[str, LiveSettlementRecord] = {}
    if settle_dir.exists():
        for p in sorted(settle_dir.glob("*.json")):
            srec = LiveSettlementRecord.model_validate_json(p.read_text(encoding="utf-8"))
            settlements[srec.packet_id] = srec

    entries: list[dict[str, object]] = []
    if commits_dir.exists() and settlements:
        for sub_dir in sorted(d for d in commits_dir.iterdir() if d.is_dir()):
            losses: list[float] = []
            valid_commits = 0
            for cpath in sorted(sub_dir.glob("*.json")):
                cm = LiveCommitment.model_validate_json(cpath.read_text(encoding="utf-8"))
                if not cm.verify_commit_timing() or not cm.verify_reveal():
                    continue
                valid_commits += 1
                settled_hit = settlements.get(cm.packet_id)
                fc = cm.revealed_forecast
                if settled_hit is not None and fc is not None:
                    brier = sum(
                        (
                            fc.state_probabilities[st]
                            - (1.0 if st == settled_hit.ground_truth_state else 0.0)
                        )
                        ** 2
                        for st in fc.state_probabilities
                    )
                    losses.append(brier)
            if losses:
                entries.append(
                    {
                        "submission_id": sub_dir.name,
                        "n_valid_commits": valid_commits,
                        "n_settled": len(losses),
                        "mean_brier": sum(losses) / len(losses),
                        "regime_index_approx": max(
                            0.0,
                            min(100.0, 50.0 + 100.0 * (1.0 - (sum(losses) / len(losses)) / 0.78)),
                        ),
                    }
                )
        entries.sort(key=lambda r: float(r["mean_brier"]))  # type: ignore[arg-type]

    summary: dict[str, object] = {
        "status": "active" if settlements else ("collecting" if packets else "initialized"),
        "updated_utc": datetime.now(tz=UTC).isoformat(),
        "n_live_packets": len(packets),
        "n_settled": len(settlements),
        "tracks_active": sorted({p.track_id for p in packets.values()}),
        "horizons_active": sorted({p.horizon for p in packets.values()}),
        "latest_packets": [
            {
                "packet_id": p.packet_id,
                "track_id": p.track_id,
                "horizon": p.horizon,
                "as_of_utc": p.as_of_utc.isoformat(),
                "settles_after_utc": p.settles_after_utc.isoformat(),
                "settled": p.packet_id in settlements,
            }
            for p in sorted(packets.values(), key=lambda x: x.as_of_utc, reverse=True)[:18]
        ],
        "entries": entries,
    }
    live_dir.mkdir(parents=True, exist_ok=True)
    (live_dir / "live_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_live_settlement(
    *,
    live_dir: Path,
    now_utc: datetime | None = None,
    cache_dir: Path | None = None,
) -> list[LiveSettlementRecord]:
    """Settle all eligible live packets whose forward window has closed."""
    now_dt = now_utc or datetime.now(tz=UTC)
    packets_dir = live_dir / "packets"
    settle_dir = live_dir / "settlements"
    settle_dir.mkdir(parents=True, exist_ok=True)

    if not packets_dir.exists():
        build_live_summary(live_dir)
        return []

    due: list[LivePacketRecord] = []
    for p in sorted(packets_dir.glob("*.json")):
        rec = LivePacketRecord.model_validate_json(p.read_text(encoding="utf-8"))
        out_s = settle_dir / f"{rec.packet_id}.json"
        if not out_s.exists() and rec.settles_after_utc + timedelta(minutes=10) <= now_dt:
            due.append(rec)

    if not due:
        build_live_summary(live_dir)
        return []

    collector = HyperliquidCollector(cache_dir=cache_dir)
    due_keys: dict[tuple[TrackId, str], list[LivePacketRecord]] = {}
    for rec in due:
        interval = "5m" if rec.horizon == "1h" else "1h"
        due_keys.setdefault((rec.track_id, interval), []).append(rec)

    bars_by_group: dict[tuple[TrackId, str], dict[str, tuple[HourlyBar, ...]]] = {}
    for (tr, interval), grp in due_keys.items():
        syms = _track_symbols(tr)
        lookback_h = 48 if interval == "5m" else 200
        min_start = min(int(r.as_of_utc.timestamp() * 1000) for r in grp) - lookback_h * 3_600_000
        max_end = max(int(r.settles_after_utc.timestamp() * 1000) for r in grp) + 3_600_000
        raw = {
            s: collector.fetch_candles(
                s, interval=interval, start_ms=min_start, end_ms=max_end, use_cache=False
            )
            for s in syms
        }
        step_ms = 300_000 if interval == "5m" else 3_600_000
        try:
            aligned, _ = align_multi_asset_bars(
                raw, bar_interval_ms=step_ms, fill_forward_max_gap_bars=3
            )
        except ValueError as exc:
            _LOG.warning("Skipping settlement alignment for (%s, %s): %s", tr, interval, exc)
            continue
        bars_by_group[(tr, interval)] = aligned

    # Determine most recent previously settled state per `(track_id, horizon)`
    prev_states: dict[tuple[TrackId, Horizon], str] = {}
    for sp in sorted(settle_dir.glob("*.json")):
        srec = LiveSettlementRecord.model_validate_json(sp.read_text(encoding="utf-8"))
        prev_states[(srec.track_id, srec.horizon)] = srec.ground_truth_state

    settled: list[LiveSettlementRecord] = []
    for rec in sorted(due, key=lambda r: r.as_of_utc):
        interval = "5m" if rec.horizon == "1h" else "1h"
        grp_bars = bars_by_group.get((rec.track_id, interval))
        if grp_bars is None:
            continue
        try:
            s_out = settle_packet_from_bars(
                pkt_rec=rec,
                aligned_bars=grp_bars,
                prev_settled_state=prev_states.get((rec.track_id, rec.horizon)),
                settled_at_utc=now_dt,
            )
        except ValueError as exc:
            _LOG.warning(
                "Deferring live settlement for %s (%s %s): %s",
                rec.packet_id,
                rec.track_id,
                rec.horizon,
                exc,
            )
            continue
        (settle_dir / f"{rec.packet_id}.json").write_text(
            s_out.model_dump_json(indent=2), encoding="utf-8"
        )
        prev_states[(rec.track_id, rec.horizon)] = s_out.ground_truth_state
        settled.append(s_out)

    build_live_summary(live_dir)
    return settled
