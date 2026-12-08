"""Comprehensive tests for intraday horizons, strategy profiles, micro metrics, and 7 baselines."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from regimebench.baselines.climatology import ClimatologyBaseline, SessionClimatologyBaseline
from regimebench.baselines.ewma_markov import EwmaMarkovBaseline
from regimebench.baselines.gbdt import WalkForwardGBDTBaseline
from regimebench.baselines.micro_baselines import (
    HawkesMicrostructureBaseline,
    MultiHorizonRidgeBaseline,
)
from regimebench.collectors.hyperliquid import DEFAULT_TOKENIZED_STOCK_SYMBOLS, FundingPoint
from regimebench.corpus import _split_samples_to_records, load_sealed_corpus, seal_corpus_to_dir
from regimebench.deidentify import audit_no_leakage
from regimebench.evaluation import (
    build_leaderboard_artifacts,
    load_and_verify_submission,
    save_submission,
    score_submission,
)
from regimebench.harnesses.starter_harness import OpenStarterHarness
from regimebench.micro_metrics import compute_micro_execution_report
from regimebench.schemas import (
    METHOD_TYPE_CATEGORY,
    METHOD_TYPE_LABELS,
    MethodType,
    RegimeForecast,
    SemanticFactorVector,
    SubmissionMetadata,
    TelemetryRecord,
)
from regimebench.taxonomy import (
    ALL_HORIZONS,
    HORIZON_PROFILES,
    INTRADAY_HORIZONS,
    REGIME_STATES,
    HourlyBar,
    TaxonomyThresholds,
    compute_physics_from_subbars,
    horizon_profile_dict,
)
from regimebench.tracks.crypto_24x7 import CRYPTO_TRACK_SPEC
from regimebench.tracks.micro import build_intraday_track_samples
from regimebench.tracks.tokenized_equities import TOKENIZED_STOCKS_TRACK_SPEC


def _synthetic_subbars(
    symbols: tuple[str, ...],
    *,
    bar_interval_ms: int,
    n_bars: int,
) -> dict[str, tuple[HourlyBar, ...]]:
    rng = random.Random(321 + bar_interval_ms)
    start_ms = int(datetime(2026, 6, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    out: dict[str, list[HourlyBar]] = {s: [] for s in symbols}
    prices = {s: 100.0 + idx * 12.0 for idx, s in enumerate(symbols)}

    for i in range(n_bars):
        ts = start_ms + i * bar_interval_ms
        phase = (i // 30) % 5
        vol = 0.008 if phase == 0 else (0.0003 if phase == 1 else 0.002)
        drift = 0.0012 if phase == 3 else 0.0
        common = rng.gauss(drift, vol)
        for s in symbols:
            idio = rng.gauss(0.0, vol * (2.6 if phase == 2 else 0.35))
            ret = common + idio
            op = prices[s]
            cl = max(1.0, op * math.exp(ret))
            spread = abs(cl - op) + op * vol * 0.7
            hi = max(op, cl) + spread * 0.45
            lo = max(0.5, min(op, cl) - spread * 0.45)
            out[s].append(
                HourlyBar(
                    ts_ms=ts, open=op, high=hi, low=lo, close=cl, volume=500.0 + (i % 40) * 15
                )
            )
            prices[s] = cl
    return {s: tuple(v) for s, v in out.items()}


def test_horizon_profiles_strategy_directives_and_subbars() -> None:
    assert set(HORIZON_PROFILES.keys()) == set(ALL_HORIZONS)
    for hz in ALL_HORIZONS:
        prof = HORIZON_PROFILES[hz]
        assert len(prof.best_fit_strategies) >= 3
        assert set(prof.state_directives.keys()) == set(REGIME_STATES)
        d = horizon_profile_dict(hz)
        assert d["horizon"] == hz
        assert isinstance(d["latency_sla_p95_ms"], float)

    assert HORIZON_PROFILES["5m"].latency_sla_p95_ms <= HORIZON_PROFILES["30m"].latency_sla_p95_ms
    assert HORIZON_PROFILES["30m"].latency_sla_p95_ms <= HORIZON_PROFILES["1h"].latency_sla_p95_ms
    assert HORIZON_PROFILES["1h"].latency_sla_p95_ms <= HORIZON_PROFILES["4h"].latency_sla_p95_ms
    assert HORIZON_PROFILES["4h"].latency_sla_p95_ms <= HORIZON_PROFILES["24h"].latency_sla_p95_ms

    bars_1m = _synthetic_subbars(("BTC", "ETH", "SOL"), bar_interval_ms=60_000, n_bars=180)
    pair = compute_physics_from_subbars(
        bars_1m,
        bar_index=130,
        window_steps=5,
        round_trip_cost_bps=4.0,
        sigma_lookback_steps=120,
        horizon_minutes=5,
    )
    assert pair is not None
    snap, fwd = pair
    assert snap.is_valid()
    assert fwd.is_valid()
    assert fwd.horizon_minutes == 5


def test_micro_execution_report_and_end_to_end_seven_baselines(tmp_path: Path) -> None:
    c_syms = ("BTC", "ETH", "SOL")
    s_syms = DEFAULT_TOKENIZED_STOCK_SYMBOLS
    c_1m = _synthetic_subbars(c_syms, bar_interval_ms=60_000, n_bars=1400)
    s_1m = _synthetic_subbars(s_syms, bar_interval_ms=60_000, n_bars=1400)
    c_5m = _synthetic_subbars(c_syms, bar_interval_ms=300_000, n_bars=1800)
    s_5m = _synthetic_subbars(s_syms, bar_interval_ms=300_000, n_bars=1800)

    c_fund: dict[str, dict[int, FundingPoint]] = {s: {} for s in c_syms}
    s_fund: dict[str, dict[int, FundingPoint]] = {s: {} for s in s_syms}
    origin_ts = min(c_1m[c_syms[0]][0].ts_ms, c_5m[c_syms[0]][0].ts_ms)
    cfg = TaxonomyThresholds(trailing_window=60, min_samples=20, min_move_cost_multiple=0.8)

    all_recs = []
    all_cfs = []
    micro_keys = (
        "ofi_proxy_z",
        "parkinson_vol_ratio",
        "amihud_illiq_z",
        "micro_jump_rate",
        "spread_proxy_bps",
        "toxicity_score",
    )

    specs = (
        ("5m", 60_000, 5, 5, 60, 20, 4, 40),
        ("30m", 300_000, 6, 6, 48, 20, 2, 40),
        ("1h", 300_000, 12, 12, 48, 20, 2, 30),
    )
    for hz, bar_ms, win_s, step_b, lb, warm, purge, n_test in specs:
        cb = c_1m if hz == "5m" else c_5m
        sb = s_1m if hz == "5m" else s_5m
        cs = build_intraday_track_samples(
            CRYPTO_TRACK_SPEC,
            cb,
            c_fund,
            horizon=hz,  # type: ignore[arg-type]
            bar_interval_ms=bar_ms,
            window_steps=win_s,
            step_bars=step_b,
            sigma_lookback_steps=lb,
            warmup_windows=warm,
            thresholds_cfg=cfg,
        )
        assert cs
        for k in micro_keys:
            assert k in cs[0].deidentified_packet.market_microstructure
        assert audit_no_leakage(cs[0].deidentified_packet).clean
        cr, ccf = _split_samples_to_records(
            "crypto-24x7",
            hz,  # type: ignore[arg-type]
            cs,
            test_windows_count=n_test,
            max_cf_base_packets=2,
            purge_gap_windows=purge,
            pair_origin_ts_ms=origin_ts,
        )
        all_recs.extend(cr)
        all_cfs.append(ccf)

        ss = build_intraday_track_samples(
            TOKENIZED_STOCKS_TRACK_SPEC,
            sb,
            s_fund,
            horizon=hz,  # type: ignore[arg-type]
            bar_interval_ms=bar_ms,
            window_steps=win_s,
            step_bars=step_b,
            sigma_lookback_steps=lb,
            warmup_windows=warm,
            thresholds_cfg=cfg,
        )
        assert ss
        sr, scf = _split_samples_to_records(
            "tokenized-stocks",
            hz,  # type: ignore[arg-type]
            ss,
            test_windows_count=n_test,
            max_cf_base_packets=2,
            purge_gap_windows=purge,
            pair_origin_ts_ms=origin_ts,
        )
        all_recs.extend(sr)
        all_cfs.append(scf)

    ds_dir = tmp_path / "replay-micro-test"
    manifest = seal_corpus_to_dir(
        output_dir=ds_dir,
        dataset_version="replay-micro-test-v1",
        tracks=("crypto-24x7", "tokenized-stocks"),
        horizons=INTRADAY_HORIZONS,
        source_summary={"test": "synthetic_micro"},
        records=all_recs,
        counterfactual_suites=all_cfs,
    )
    corpus = load_sealed_corpus(ds_dir, verify_hashes=True)

    sub_root = tmp_path / "submissions"
    runners = [
        ClimatologyBaseline(),
        SessionClimatologyBaseline(),
        EwmaMarkovBaseline(),
        HawkesMicrostructureBaseline(),
        MultiHorizonRidgeBaseline(refit_interval=20),
        WalkForwardGBDTBaseline(backend="sklearn", refit_interval=20),
        OpenStarterHarness(adapter=None),
    ]
    for r in runners:
        mt: MethodType = r.method_type  # type: ignore[assignment]
        fc_map = {}
        cf_map = {}
        for tr in ("crypto-24x7", "tokenized-stocks"):
            for hz in INTRADAY_HORIZONS:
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
            authors=("Thomas", "Sean"),
            created_utc=datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
        )
        sc = score_submission(
            metadata=meta,
            corpus=corpus,
            forecasts_by_packet_id=fc_map,
            cf_forecasts_by_case_id=cf_map,
            n_boot=100,
        )
        assert sc.micro_metrics is not None
        assert len(sc.micro_metrics) == 6
        assert sc.gate_a_pass_rate == 1.0
        out_dir = sub_root / meta.submission_id
        save_submission(
            out_dir=out_dir,
            scorecard=sc,
            forecasts_by_packet_id=fc_map,
            cf_forecasts_by_case_id=cf_map,
        )
        verified = load_and_verify_submission(out_dir, corpus=corpus, n_boot=100)
        assert math.isclose(
            verified.composite_regime_index, sc.composite_regime_index, rel_tol=1e-9
        )

    # Also drop a mismatched dataset submission inside sub_root to test isolation filtering
    foreign_dir = sub_root / "foreign_entry"
    foreign_dir.mkdir(parents=True, exist_ok=True)
    foreign_meta = SubmissionMetadata(
        submission_id="foreign_entry",
        name="Foreign Entry",
        category="models_ml",
        method_type="non_llm_baseline",
        method_label="Non-LLM Baseline",
        dataset_version="other-dataset-v99",
        dataset_sha256="b" * 64,
        provider="builtin",
        model_id="clim",
        authors=("Thomas",),
        created_utc=datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
    )
    (foreign_dir / "metadata.json").write_text(foreign_meta.model_dump_json(), encoding="utf-8")

    lb = build_leaderboard_artifacts(
        submissions_dir=sub_root,
        corpus_dir=ds_dir,
        out_json=tmp_path / "lb_micro.json",
        out_md=tmp_path / "LB_MICRO.md",
    )
    assert len(lb["entries"]) == 7  # type: ignore[arg-type]
    assert (tmp_path / "LB_MICRO.md").exists()

    # Direct unit test of compute_micro_execution_report SLA boundary
    te_5m = corpus.slice_windows("crypto-24x7", "5m", "test")[:5]
    slow_fcs = [
        RegimeForecast(
            packet_id=w.packet.packet_id,
            track_id="crypto-24x7",
            as_of_utc=w.packet.as_of_utc,
            emitted_at_utc=w.packet.as_of_utc + timedelta(seconds=1),
            system_version="slow-test",
            horizon="5m",
            regime_state="STRESS_LIQUIDITY",
            state_probabilities={
                "STRESS_LIQUIDITY": 0.6,
                "QUIET_ILLIQUID": 0.1,
                "DISPERSION_IDIO": 0.1,
                "TREND_ORDERLY": 0.1,
                "RANGE_ACTIVE": 0.1,
            },
            transition_hazard=0.7,
            directional_tilt=0.0,
            epistemic_uncertainty=0.3,
            semantic_factors=SemanticFactorVector(
                macro_surprise_shock=0.0,
                liquidity_stress=0.6,
                catalyst_repricing_risk=0.2,
                cross_asset_contagion=0.5,
                narrative_crowding=0.0,
                catalyst_tag="none",
            ),
            causal_rationale=("[sig:rv_z] Slow model exceeding 5m latency budget.",),
            skeptic_rebuttal="High latency prevents passive quote cancelation before adverse fills.",
            telemetry=TelemetryRecord(latency_ms=450.0),
        )
        for w in te_5m
    ]
    rep = compute_micro_execution_report(slow_fcs, te_5m, regime_index=52.0)
    assert not rep.meets_latency_sla
    assert rep.latency_sla_pass_rate == 0.0
    assert 0.0 <= rep.micro_readiness_score <= 100.0
