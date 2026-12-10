"""Tests for v0.3 `commodities-fx` track, session fees, CLI parsing, and `1h` live-commit."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

from regimebench.cli import _parse_horizons, _parse_tracks
from regimebench.collectors.hyperliquid import DEFAULT_COMMODITY_FX_SYMBOLS
from regimebench.deidentify import audit_no_leakage
from regimebench.economic_utility import session_fee_bps
from regimebench.harnesses.starter_harness import (
    _stage2_deterministic_synthesis,
    extract_stage1_evidence,
)
from regimebench.live.ledger import LivePacketRecord
from regimebench.live.runner import (
    _build_live_1h_packet_and_threshold,
    build_live_summary,
    commit_forecast_to_live_dir,
    run_live_settlement,
    run_live_snapshot,
    settle_packet_from_bars,
)
from regimebench.schemas import ALL_TRACK_IDS
from regimebench.taxonomy import HORIZON_TO_MINUTES, REGIME_STATES, HourlyBar
from regimebench.tracks import (
    COMMODITIES_FX_TRACK_SPEC,
    TRACK_REGISTRY,
    build_commodities_fx_samples,
)


def _make_synthetic_bars(
    symbols: tuple[str, ...],
    *,
    n_bars: int,
    step_ms: int,
    start_utc: datetime,
) -> dict[str, list[HourlyBar]]:
    start_ms = int(start_utc.timestamp() * 1000)
    out: dict[str, list[HourlyBar]] = {}
    for s_idx, sym in enumerate(symbols):
        bars: list[HourlyBar] = []
        price = 100.0 + 25.0 * s_idx
        for i in range(n_bars):
            ts_ms = start_ms + i * step_ms
            wave = 0.0028 * math.sin((i + s_idx * 5) / 6.0) + 0.0014 * math.cos(
                (i * (s_idx + 1)) / 11.0
            )
            drift = 0.00025 * ((s_idx % 3) - 1)
            next_close = max(1.0, price * math.exp(wave + drift))
            hi = max(price, next_close) * (1.0 + 0.0018 + 0.0006 * (i % 4 == 0))
            lo = min(price, next_close) * (1.0 - 0.0018 - 0.0005 * (i % 5 == 0))
            bars.append(
                HourlyBar(
                    ts_ms=ts_ms,
                    open=round(price, 6),
                    high=round(hi, 6),
                    low=round(lo, 6),
                    close=round(next_close, 6),
                    volume=1200.0 + 180.0 * ((i + s_idx) % 7),
                )
            )
            price = next_close
        out[sym] = bars
    return out


def test_commodities_fx_track_and_deidentification() -> None:
    assert "commodities-fx" in ALL_TRACK_IDS
    assert "commodities-fx" in TRACK_REGISTRY
    assert COMMODITIES_FX_TRACK_SPEC.symbols == DEFAULT_COMMODITY_FX_SYMBOLS
    assert session_fee_bps("commodities-fx", "weekend_closed") == 18.0
    assert session_fee_bps("commodities-fx", "us_rth") == 6.0

    bars = _make_synthetic_bars(
        DEFAULT_COMMODITY_FX_SYMBOLS,
        n_bars=550,
        step_ms=3_600_000,
        start_utc=datetime(2026, 10, 1, 0, 0, tzinfo=UTC),
    )
    samples = build_commodities_fx_samples(
        bars,
        {},
        horizon="4h",
        warmup_windows=60,
    )
    assert len(samples) >= 30

    banned = (
        "xyz:gold",
        "xyz:silver",
        "xyz:cl",
        "xyz:jpy",
        "xyz:eur",
        "gold",
        "silver",
        "crude",
        "usdjpy",
        "eurusd",
    )
    for sample in samples:
        assert sample.track_id == "commodities-fx"
        audit_no_leakage(sample.deidentified_packet)
        dumped = sample.deidentified_packet.model_dump_json().lower()
        for token in banned:
            assert token not in dumped


def test_live_1h_snapshot_commit_and_settle_commodities_fx(tmp_path: Path) -> None:
    full_bars = _make_synthetic_bars(
        DEFAULT_COMMODITY_FX_SYMBOLS,
        n_bars=2400,
        step_ms=300_000,
        start_utc=datetime(2026, 11, 1, 0, 0, tzinfo=UTC),
    )
    prefix_bars = {sym: seq[:-12] for sym, seq in full_bars.items()}

    pkt, th, sess_bucket, p4_ret = _build_live_1h_packet_and_threshold(
        track_id="commodities-fx",
        aligned_5m_bars=prefix_bars,
    )
    assert pkt.horizon == "1h"
    assert pkt.track_id == "commodities-fx"

    rec = LivePacketRecord(
        packet_id=pkt.packet_id,
        track_id="commodities-fx",
        horizon="1h",
        as_of_utc=pkt.as_of_utc,
        settles_after_utc=pkt.as_of_utc + timedelta(minutes=HORIZON_TO_MINUTES["1h"]),
        session_bucket=sess_bucket,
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
    packets_dir = tmp_path / "packets"
    packets_dir.mkdir(parents=True, exist_ok=True)
    pkt_name = f"{rec.track_id}_{rec.horizon}_{rec.as_of_utc.strftime('%Y%m%dT%H%MZ')}.json"
    (packets_dir / pkt_name).write_text(rec.model_dump_json(indent=2), encoding="utf-8")

    ev = extract_stage1_evidence(pkt)
    fc = _stage2_deterministic_synthesis(pkt, ev, 0.25)
    commit_forecast_to_live_dir(
        live_dir=tmp_path,
        submission_id="starter_harness_deterministic",
        packet_record=rec,
        forecast=fc,
        committed_at_utc=pkt.as_of_utc + timedelta(minutes=5),
    )

    srec = settle_packet_from_bars(
        pkt_rec=rec,
        aligned_bars=full_bars,
        settled_at_utc=rec.settles_after_utc + timedelta(minutes=1),
    )
    assert srec.horizon == "1h"
    assert srec.track_id == "commodities-fx"
    assert srec.ground_truth_state in REGIME_STATES

    settle_dir = tmp_path / "settlements"
    settle_dir.mkdir(parents=True, exist_ok=True)
    (settle_dir / pkt_name).write_text(srec.model_dump_json(indent=2), encoding="utf-8")

    summary = build_live_summary(tmp_path)
    assert summary["n_live_packets"] == 1
    assert summary["n_settled"] == 1
    assert "commodities-fx" in summary["tracks_active"]  # type: ignore[operator]
    assert "1h" in summary["horizons_active"]  # type: ignore[operator]
    entries = summary["entries"]
    assert isinstance(entries, list) and len(entries) == 1


def test_cli_track_and_horizon_parsers() -> None:
    assert _parse_tracks("commodities-fx") == ("commodities-fx",)
    assert _parse_tracks("crypto-24x7,commodities-fx") == (
        "crypto-24x7",
        "commodities-fx",
    )
    assert _parse_tracks("all") == ALL_TRACK_IDS
    assert _parse_horizons("1h,4h,24h") == ("1h", "4h", "24h")


def test_run_live_snapshot_and_settlement_pass_5m_interval_for_1h(
    tmp_path: Path, monkeypatch
) -> None:
    import regimebench.live.runner as live_runner

    start_utc = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    full_bars = _make_synthetic_bars(
        DEFAULT_COMMODITY_FX_SYMBOLS,
        n_bars=2400,
        step_ms=300_000,
        start_utc=start_utc,
    )
    # 5m bars through prefix end; remaining 16 bars (80m) arrive later for 1h settlement
    cutoff_ms = full_bars[DEFAULT_COMMODITY_FX_SYMBOLS[0]][-16].ts_ms

    class _FakeCollector:
        def __init__(self, cache_dir: Path | None = None) -> None:
            self.cache_dir = cache_dir

        def fetch_candles(
            self,
            coin: str,
            *,
            interval: str,
            start_ms: int,
            end_ms: int,
            use_cache: bool = False,
        ) -> tuple[HourlyBar, ...]:
            assert interval == "5m"
            return tuple(b for b in full_bars[coin] if b.ts_ms <= end_ms and b.ts_ms >= start_ms)

    # First run snapshot as-of cutoff (with only <= cutoff bars visible)
    class _PrefixCollector(_FakeCollector):
        def fetch_candles(
            self,
            coin: str,
            *,
            interval: str,
            start_ms: int,
            end_ms: int,
            use_cache: bool = False,
        ) -> tuple[HourlyBar, ...]:
            assert interval == "5m"
            return tuple(
                b
                for b in full_bars[coin]
                if b.ts_ms <= min(cutoff_ms, end_ms) and b.ts_ms >= start_ms
            )

    monkeypatch.setattr(live_runner, "HyperliquidCollector", _PrefixCollector)
    monkeypatch.setattr(live_runner, "fetch_deribit_dvol", lambda *a, **kw: {})
    # Freeze datetime.now inside runner module to cutoff + 15m so snapped_1h hits exact 5m bar
    snapped_1h_ts = datetime.fromtimestamp(cutoff_ms / 1000, tz=UTC).replace(
        minute=0, second=0, microsecond=0
    )

    class _FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return snapped_1h_ts + timedelta(minutes=15)

    monkeypatch.setattr(live_runner, "datetime", _FakeDT)
    emitted = run_live_snapshot(
        live_dir=tmp_path,
        tracks=("commodities-fx",),
        horizons=("1h",),
        auto_commit_open_baselines=False,
    )
    assert len(emitted) == 1
    assert emitted[0].horizon == "1h"

    # Now switch to full 5m bars (after settlement time) and add an incomplete dummy 1h packet
    monkeypatch.setattr(live_runner, "HyperliquidCollector", _FakeCollector)
    bad_rec = emitted[0].model_copy(
        update={
            "packet_id": "a" * 64,
            "packet_sha256": "a" * 64,
            "as_of_utc": start_utc - timedelta(days=5),
            "settles_after_utc": start_utc - timedelta(days=5) + timedelta(hours=1),
        }
    )
    (tmp_path / "packets" / "commodities-fx_1h_missing.json").write_text(
        bad_rec.model_dump_json(indent=2), encoding="utf-8"
    )
    settled = run_live_settlement(
        live_dir=tmp_path,
        now_utc=emitted[0].settles_after_utc + timedelta(minutes=20),
    )
    assert len(settled) == 1
    assert settled[0].packet_id == emitted[0].packet_id
