"""End-to-end synthetic pipeline tests: corpus -> baselines -> verify -> leaderboard -> live."""

from __future__ import annotations

import json
import math
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from regimebench.baselines.climatology import ClimatologyBaseline, SessionClimatologyBaseline
from regimebench.baselines.ewma_markov import EwmaMarkovBaseline
from regimebench.baselines.gbdt import WalkForwardGBDTBaseline
from regimebench.collectors.hyperliquid import DEFAULT_TOKENIZED_STOCK_SYMBOLS, FundingPoint
from regimebench.corpus import _split_samples_to_records, load_sealed_corpus, seal_corpus_to_dir
from regimebench.evaluation import (
    build_leaderboard_artifacts,
    load_and_verify_submission,
    save_submission,
    score_submission,
)
from regimebench.harnesses.starter_harness import (
    OpenStarterHarness,
    _stage2_deterministic_synthesis,
    extract_stage1_evidence,
)
from regimebench.live.ledger import LivePacketRecord, compute_forecast_digest
from regimebench.live.runner import (
    build_live_summary,
    commit_forecast_to_live_dir,
    settle_packet_from_bars,
)
from regimebench.schemas import (
    METHOD_TYPE_CATEGORY,
    METHOD_TYPE_LABELS,
    MethodType,
    SubmissionMetadata,
)
from regimebench.taxonomy import (
    HORIZON_TO_HOURS,
    HourlyBar,
    TaxonomyThresholds,
)
from regimebench.tracks.crypto_24x7 import build_crypto_samples
from regimebench.tracks.tokenized_equities import build_tokenized_stock_samples


def _synthetic_bars(
    symbols: tuple[str, ...], *, n_hours: int = 1300
) -> dict[str, tuple[HourlyBar, ...]]:
    rng = random.Random(123)
    start_ms = int(datetime(2026, 5, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    out: dict[str, list[HourlyBar]] = {s: [] for s in symbols}
    prices = {s: 100.0 + idx * 10.0 for idx, s in enumerate(symbols)}

    for h in range(n_hours):
        ts = start_ms + h * 3_600_000
        regime_phase = (h // 24) % 5
        vol = 0.015 if regime_phase == 0 else (0.0008 if regime_phase == 1 else 0.004)
        drift = 0.002 if regime_phase == 3 else 0.0
        common = rng.gauss(drift, vol)
        for s in symbols:
            idio = rng.gauss(0.0, vol * (2.5 if regime_phase == 2 else 0.4))
            ret = common + idio
            op = prices[s]
            cl = max(1.0, op * math.exp(ret))
            spread = abs(cl - op) + op * vol * 0.6
            hi = max(op, cl) + spread * 0.4
            lo = max(0.5, min(op, cl) - spread * 0.4)
            out[s].append(
                HourlyBar(ts_ms=ts, open=op, high=hi, low=lo, close=cl, volume=1000.0 + h % 50)
            )
            prices[s] = cl
    return {s: tuple(v) for s, v in out.items()}


def test_end_to_end_corpus_verify_leaderboard_and_live(tmp_path: Path) -> None:
    c_syms = ("BTC", "ETH", "SOL")
    s_syms = DEFAULT_TOKENIZED_STOCK_SYMBOLS
    c_bars = _synthetic_bars(c_syms, n_hours=1350)
    s_bars = _synthetic_bars(s_syms, n_hours=1350)

    c_fund: dict[str, dict[int, FundingPoint]] = {s: {} for s in c_syms}
    s_fund: dict[str, dict[int, FundingPoint]] = {s: {} for s in s_syms}
    dvol = {b.ts_ms: 55.0 + (idx % 12) for idx, b in enumerate(c_bars["BTC"])}

    all_recs = []
    all_cfs = []
    cfg = TaxonomyThresholds(trailing_window=90, min_samples=20)
    for hz in ("4h", "24h"):
        cs = build_crypto_samples(
            c_bars, c_fund, dvol, dvol, horizon=hz, warmup_windows=30, thresholds_cfg=cfg
        )  # type: ignore[arg-type]
        cr, ccf = _split_samples_to_records(
            "crypto-24x7", hz, cs, test_windows_count=40, max_cf_base_packets=2
        )  # type: ignore[arg-type]
        all_recs.extend(cr)
        all_cfs.append(ccf)

        ss = build_tokenized_stock_samples(
            s_bars, s_fund, horizon=hz, warmup_windows=30, thresholds_cfg=cfg
        )  # type: ignore[arg-type]
        sr, scf = _split_samples_to_records(
            "tokenized-stocks", hz, ss, test_windows_count=40, max_cf_base_packets=2
        )  # type: ignore[arg-type]
        all_recs.extend(sr)
        all_cfs.append(scf)

    ds_dir = tmp_path / "replay-v1"
    manifest = seal_corpus_to_dir(
        output_dir=ds_dir,
        dataset_version="replay-test-v1",
        tracks=("crypto-24x7", "tokenized-stocks"),
        horizons=("4h", "24h"),
        source_summary={"test": "synthetic"},
        records=all_recs,
        counterfactual_suites=all_cfs,
    )
    assert manifest.counts["test_windows"] == 160
    assert (ds_dir / "train.parquet").exists()
    assert (ds_dir / "test.parquet").exists()

    corpus = load_sealed_corpus(ds_dir, verify_hashes=True)
    sub_root = tmp_path / "submissions" / "baselines"

    runners = [
        ClimatologyBaseline(),
        SessionClimatologyBaseline(),
        EwmaMarkovBaseline(),
        WalkForwardGBDTBaseline(backend="sklearn", refit_interval=20),
        OpenStarterHarness(adapter=None),
    ]
    for r in runners:
        mt: MethodType = r.method_type  # type: ignore[assignment]
        fc_map = {}
        cf_map = {}
        for tr in ("crypto-24x7", "tokenized-stocks"):
            for hz in ("4h", "24h"):
                tr_w = corpus.slice_windows(tr, hz, "train")  # type: ignore[arg-type]
                te_w = corpus.slice_windows(tr, hz, "test")  # type: ignore[arg-type]
                cases = corpus.counterfactual_cases(tr, hz)  # type: ignore[arg-type]
                p, cp = r.fit_and_predict(tr_w, te_w, [c.perturbed_packet for c in cases])
                fc_map.update(p)
                for c in cases:
                    cf_map[c.case_id] = cp[c.perturbed_packet.packet_id]

        meta = SubmissionMetadata(
            submission_id=r.baseline_id.replace("-", "_"),
            name=r.name,
            category=METHOD_TYPE_CATEGORY[mt],
            method_type=mt,
            method_label=METHOD_TYPE_LABELS[mt],
            dataset_version=manifest.dataset_version,
            dataset_sha256=manifest.dataset_sha256,
            provider="builtin",
            model_id=r.baseline_id,
            open_weights=True,
            open_harness=True,
            authors=("wenqingyu", "Sean"),
            created_utc=datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
        )
        sc = score_submission(
            metadata=meta,
            corpus=corpus,
            forecasts_by_packet_id=fc_map,
            cf_forecasts_by_case_id=cf_map,
            n_boot=200,
        )
        out_dir = sub_root / meta.submission_id
        save_submission(
            out_dir=out_dir,
            scorecard=sc,
            forecasts_by_packet_id=fc_map,
            cf_forecasts_by_case_id=cf_map,
        )
        verified = load_and_verify_submission(out_dir, corpus=corpus, n_boot=200)
        assert math.isclose(
            verified.composite_regime_index, sc.composite_regime_index, rel_tol=1e-9
        )

    # Check tamper detection on scorecard.json
    gbdt_sc_path = sub_root / "walkforward_gbdt" / "scorecard.json"
    tampered = json.loads(gbdt_sc_path.read_text(encoding="utf-8"))
    tampered["composite_regime_index"] = 99.9
    gbdt_sc_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="scorecard mismatch"):
        load_and_verify_submission(sub_root / "walkforward_gbdt", corpus=corpus, n_boot=200)

    # Fix tampered file back so leaderboard build succeeds cleanly
    verified_gbdt = (
        load_and_verify_submission(sub_root / "walkforward_gbdt", corpus=corpus, n_boot=200)
        if False
        else None
    )
    del verified_gbdt
    # Remove tampered scorecard file so verify recomputes or restore original
    gbdt_sc_path.unlink()
    lb = build_leaderboard_artifacts(
        submissions_dir=sub_root,
        corpus_dir=ds_dir,
        out_json=tmp_path / "leaderboard.json",
        out_md=tmp_path / "LEADERBOARD.md",
    )
    entries = lb["entries"]
    assert isinstance(entries, list) and len(entries) == 5

    # Test Live Commit-Before-Close + Deterministic Settlement end-to-end
    live_dir = tmp_path / "live"
    bar_idx = 600
    snap_ts = c_bars["BTC"][bar_idx].ts_ms
    as_of = datetime.fromtimestamp(snap_ts / 1000.0, tz=UTC)
    sample_pkt = corpus.slice_windows("crypto-24x7", "4h", "test")[0].packet.model_copy(
        update={"as_of_utc": as_of, "is_deidentified": False}
    )
    live_rec = LivePacketRecord(
        packet_id=sample_pkt.packet_id,
        track_id="crypto-24x7",
        horizon="4h",
        as_of_utc=as_of,
        settles_after_utc=as_of + timedelta(hours=HORIZON_TO_HOURS["4h"]),
        session_bucket="us_hours",
        packet=sample_pkt,
        thresholds_snapshot={
            "q_vol_stress": 0.012,
            "q_vol_quiet": 0.002,
            "q_disp_high": 0.005,
            "q_sync_low": 0.4,
            "q_er_high": 0.65,
            "step_return_sigma": 0.004,
        },
        past_4h_return=0.002,
        packet_sha256=sample_pkt.packet_id,
    )
    fc_live = _stage2_deterministic_synthesis(sample_pkt, extract_stage1_evidence(sample_pkt), 0.1)
    cm = commit_forecast_to_live_dir(
        live_dir=live_dir,
        submission_id="starter_harness_deterministic",
        packet_record=live_rec,
        forecast=fc_live,
        committed_at_utc=as_of + timedelta(minutes=2),
    )
    assert cm.verify_commit_timing()
    assert cm.verify_reveal()
    assert compute_forecast_digest(fc_live) == cm.forecast_sha256

    (live_dir / "packets").mkdir(parents=True, exist_ok=True)
    (live_dir / "packets" / "sample.json").write_text(live_rec.model_dump_json(), encoding="utf-8")
    settled = settle_packet_from_bars(
        pkt_rec=live_rec, aligned_bars=c_bars, settled_at_utc=as_of + timedelta(hours=5)
    )
    (live_dir / "settlements").mkdir(parents=True, exist_ok=True)
    (live_dir / "settlements" / f"{settled.packet_id}.json").write_text(
        settled.model_dump_json(), encoding="utf-8"
    )
    live_sum = build_live_summary(live_dir)
    assert live_sum["n_settled"] == 1
