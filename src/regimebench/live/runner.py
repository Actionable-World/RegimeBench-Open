"""Live packet snapshotter, pre-close committer, and deterministic post-horizon settler."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from regimebench.collectors.deribit import fetch_deribit_dvol
from regimebench.collectors.hyperliquid import (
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
    HORIZONS,
    CausalThresholdPoint,
    HourlyBar,
    PhysicsSnapshot,
    TaxonomyThresholds,
    compute_causal_thresholds,
    compute_physics_from_bars,
    label_forward_regime,
)


def _snap_to_4h_boundary(dt: datetime) -> datetime:
    utc = dt.astimezone(UTC)
    floored_hour = (utc.hour // 4) * 4
    return utc.replace(hour=floored_hour, minute=0, second=0, microsecond=0)


def _build_live_past_packet_and_threshold(
    *,
    track_id: TrackId,
    horizon: Horizon,
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    dvol_btc: Mapping[int, float] | None = None,
) -> tuple[MarketPacket, CausalThresholdPoint, str, float]:
    """Construct the latest strictly causal live packet & trailing threshold (no future bars needed)."""
    symbols = sorted(aligned_bars.keys())
    total_bars = len(aligned_bars[symbols[0]])
    horizon_h = HORIZON_TO_HOURS[horizon]
    cfg = TaxonomyThresholds()

    # Build trailing PhysicsSnapshots stepping by 4h up to the last closed bar
    step_hours = 4
    min_start = max(168, horizon_h + 1)
    snaps: list[PhysicsSnapshot] = []
    step_bar_indices: list[int] = []
    for idx in range(min_start, total_bars):
        ts_ms = aligned_bars[symbols[0]][idx].ts_ms
        if ts_ms % (step_hours * 3_600_000) != 0:
            continue
        # Compute strictly past physics over `[idx - horizon_h + 1 .. idx]`
        past_rets: list[list[float]] = []
        for sym in symbols:
            bars = aligned_bars[sym]
            rs = [
                math.log(max(1e-12, bars[j].close) / max(1e-12, bars[j - 1].close))
                for j in range(idx - horizon_h + 1, idx + 1)
            ]
            past_rets.append(rs)

        basket_rets = [
            sum(past_rets[a][h] for a in range(len(symbols))) / len(symbols)
            for h in range(horizon_h)
        ]
        vol = math.sqrt(sum(r * r for r in basket_rets) / horizon_h)
        net_r = sum(basket_rets)
        sum_abs = sum(abs(r) for r in basket_rets)
        er = min(1.0, max(0.0, abs(net_r) / sum_abs)) if sum_abs > 1e-12 else 0.0

        disps: list[float] = []
        syncs: list[float] = []
        for h in range(horizon_h):
            cross = [past_rets[a][h] for a in range(len(symbols))]
            m_r = sum(cross) / len(cross)
            disps.append(math.sqrt(max(0.0, sum((r - m_r) ** 2 for r in cross) / len(cross))))
            pos_c = sum(1 for r in cross if r > 1e-12)
            neg_c = sum(1 for r in cross if r < -1e-12)
            syncs.append(max(pos_c, neg_c) / len(cross) if (pos_c + neg_c) > 0 else 0.5)

        sigma_start = max(1, idx - 167)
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

    if len(snaps) < cfg.min_samples:
        raise ValueError(
            f"insufficient live trailing history ({len(snaps)} steps) for {track_id}/{horizon}"
        )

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
            / max(1e-12, aligned_bars[sym][latest_idx - 4].close)
        )
        for sym in symbols
    ) / len(symbols)

    cost_bps = 4.0 if track_id == "crypto-24x7" else 6.0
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
    exo: dict[str, ScalarValue] = {
        "round_trip_cost_bps": cost_bps,
    }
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
    if track_id == "tokenized-stocks":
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
            vals = [v for ts, v in sorted(dvol_btc.items()) if ts <= latest_snap.ts_ms][-180:]
            if vals:
                m_dv = sum(vals) / len(vals)
                s_dv = math.sqrt(max(0.0, sum((x - m_dv) ** 2 for x in vals) / len(vals)))
                exo["dvol_c1_z"] = round((vals[-1] - m_dv) / s_dv, 4) if s_dv > 1e-6 else 0.0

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
    tracks: tuple[TrackId, ...] = ("crypto-24x7", "tokenized-stocks"),
    lookback_days: int = 45,
    cache_dir: Path | None = None,
    auto_commit_open_baselines: bool = True,
    replay_corpus_dir: Path | None = Path("datasets/replay-v1"),
) -> list[LivePacketRecord]:
    """Snapshot the latest closed 4h UTC boundary across live tracks & horizons."""
    now_utc = datetime.now(tz=UTC)
    # Use the latest fully closed hour inside a 4h boundary
    snapped_end = _snap_to_4h_boundary(now_utc - timedelta(hours=1))
    end_ms = int(snapped_end.timestamp() * 1000)
    start_ms = end_ms - lookback_days * 24 * 3_600_000

    collector = HyperliquidCollector(cache_dir=cache_dir)
    packets_dir = live_dir / "packets"
    packets_dir.mkdir(parents=True, exist_ok=True)

    dvol_btc = fetch_deribit_dvol("BTC", start_ms=start_ms, end_ms=end_ms, cache_dir=cache_dir)
    emitted: list[LivePacketRecord] = []

    from regimebench.baselines.climatology import SessionClimatologyBaseline
    from regimebench.baselines.ewma_markov import EwmaMarkovBaseline
    from regimebench.baselines.gbdt import WalkForwardGBDTBaseline
    from regimebench.corpus import load_sealed_corpus
    from regimebench.harnesses.starter_harness import _stage2_deterministic_synthesis

    replay_corpus = None
    if (
        auto_commit_open_baselines
        and replay_corpus_dir is not None
        and (replay_corpus_dir / "manifest.json").exists()
    ):
        replay_corpus = load_sealed_corpus(replay_corpus_dir, verify_hashes=False)

    for tr in tracks:
        syms = DEFAULT_CRYPTO_SYMBOLS if tr == "crypto-24x7" else DEFAULT_TOKENIZED_STOCK_SYMBOLS
        raw = {
            s: collector.fetch_hourly_candles(s, start_ms=start_ms, end_ms=end_ms, use_cache=False)
            for s in syms
        }
        aligned, _ = align_multi_asset_bars(raw)
        for hz in HORIZONS:
            pkt, th, sess_b, p4_ret = _build_live_past_packet_and_threshold(
                track_id=tr,
                horizon=hz,
                aligned_bars=aligned,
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
                settles_after_utc=pkt.as_of_utc + timedelta(hours=HORIZON_TO_HOURS[hz]),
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
                if replay_corpus is not None:
                    hist_w = [
                        *replay_corpus.slice_windows(tr, hz, "train"),
                        *replay_corpus.slice_windows(tr, hz, "test"),
                    ]
                    if hist_w:
                        live_runners: tuple[tuple[str, object], ...] = (
                            ("session_climatology", SessionClimatologyBaseline()),
                            ("ewma_markov", EwmaMarkovBaseline()),
                            ("walkforward_gbdt", WalkForwardGBDTBaseline(backend="sklearn")),
                        )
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
    """Deterministically settle one `LivePacketRecord` from aligned realized 1h bars."""
    symbols = sorted(aligned_bars.keys())
    ts_target = int(pkt_rec.as_of_utc.timestamp() * 1000)
    bar_idx = next(
        (i for i, b in enumerate(aligned_bars[symbols[0]]) if b.ts_ms == ts_target), None
    )
    if bar_idx is None:
        raise ValueError(f"decision timestamp {pkt_rec.as_of_utc.isoformat()} not found in bars")

    h_hours = HORIZON_TO_HOURS[pkt_rec.horizon]
    cost_bps = 4.0 if pkt_rec.track_id == "crypto-24x7" else 6.0
    res = compute_physics_from_bars(
        aligned_bars,
        bar_index=bar_idx,
        horizon_hours=h_hours,
        round_trip_cost_bps=cost_bps,
    )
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
    lbl = label_forward_regime(th, fwd)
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
        "latest_packets": [
            {
                "packet_id": p.packet_id,
                "track_id": p.track_id,
                "horizon": p.horizon,
                "as_of_utc": p.as_of_utc.isoformat(),
                "settles_after_utc": p.settles_after_utc.isoformat(),
                "settled": p.packet_id in settlements,
            }
            for p in sorted(packets.values(), key=lambda x: x.as_of_utc, reverse=True)[:12]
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
    min_start = min(int(r.as_of_utc.timestamp() * 1000) for r in due) - 200 * 3_600_000
    max_end = max(int(r.settles_after_utc.timestamp() * 1000) for r in due) + 3_600_000

    bars_by_track: dict[TrackId, dict[str, tuple[HourlyBar, ...]]] = {}
    for tr in {r.track_id for r in due}:
        syms = DEFAULT_CRYPTO_SYMBOLS if tr == "crypto-24x7" else DEFAULT_TOKENIZED_STOCK_SYMBOLS
        raw = {
            s: collector.fetch_hourly_candles(
                s, start_ms=min_start, end_ms=max_end, use_cache=False
            )
            for s in syms
        }
        aligned, _ = align_multi_asset_bars(raw)
        bars_by_track[tr] = aligned

    # Determine most recent previously settled state per `(track_id, horizon)`
    prev_states: dict[tuple[TrackId, Horizon], str] = {}
    for sp in sorted(settle_dir.glob("*.json")):
        srec = LiveSettlementRecord.model_validate_json(sp.read_text(encoding="utf-8"))
        prev_states[(srec.track_id, srec.horizon)] = srec.ground_truth_state

    settled: list[LiveSettlementRecord] = []
    for rec in sorted(due, key=lambda r: r.as_of_utc):
        s_out = settle_packet_from_bars(
            pkt_rec=rec,
            aligned_bars=bars_by_track[rec.track_id],
            prev_settled_state=prev_states.get((rec.track_id, rec.horizon)),
            settled_at_utc=now_dt,
        )
        (settle_dir / f"{rec.packet_id}.json").write_text(
            s_out.model_dump_json(indent=2), encoding="utf-8"
        )
        prev_states[(rec.track_id, rec.horizon)] = s_out.ground_truth_state
        settled.append(s_out)

    build_live_summary(live_dir)
    return settled
