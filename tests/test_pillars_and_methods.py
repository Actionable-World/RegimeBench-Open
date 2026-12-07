"""Tests for method-type labels, counterfactuals, economic utility, coherence & Pareto."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from regimebench.counterfactuals import (
    evaluate_counterfactual_sensitivity,
    generate_perturbation_suite,
)
from regimebench.deidentify import deidentify_packet
from regimebench.economic_utility import EconomicWindowInput, compute_economic_utility
from regimebench.harnesses.starter_harness import OpenStarterHarness
from regimebench.horizon_coherence import compute_horizon_coherence
from regimebench.pareto import compute_pareto_stats, mark_pareto_frontier
from regimebench.schemas import (
    MarketPacket,
    RegimeForecast,
    SemanticFactorVector,
    SubmissionMetadata,
    TelemetryRecord,
)


def _sample_packet(horizon: str = "4h", step_rv_z: float = 0.0) -> MarketPacket:
    as_of = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
    raw = MarketPacket.build(
        track_id="crypto-24x7",
        as_of_utc=as_of,
        horizon=horizon,  # type: ignore[arg-type]
        universe=("BTC", "ETH", "SOL"),
        market_microstructure={
            "rv_z": step_rv_z,
            "max_ret_sigma": 1.1,
            "path_efficiency": 0.35,
            "disp_z": 0.0,
            "sync": 0.55,
            "range_cost_ratio": 5.0,
            "past_4h_ret_bps": 25.0,
            "event_jump": False,
            "prev_settled_state": "RANGE_ACTIVE",
        },
        structured_exogenous={
            "session_bucket": "us_hours",
            "dvol_c1_z": 0.1,
            "funding_z": 0.2,
            "imminent_macro_4h": False,
            "imminent_macro_24h": False,
        },
    )
    return deidentify_packet(raw).packet


def test_method_type_metadata_enforcement() -> None:
    ds_sha = "a" * 64
    meta = SubmissionMetadata(
        submission_id="gbdt_test",
        name="Walk-Forward GBDT",
        category="models_ml",
        method_type="non_llm_algorithm",
        method_label="Non-LLM Algorithm",
        dataset_version="replay-v1",
        dataset_sha256=ds_sha,
        provider="builtin",
        model_id="histgbm",
        authors=("wenqingyu", "Sean"),
        created_utc=datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
    )
    assert meta.method_label == "Non-LLM Algorithm"

    with pytest.raises(ValueError, match="conflicts with method_type"):
        SubmissionMetadata(
            submission_id="bad_cat",
            name="Bad",
            category="agent_harness",
            method_type="zero_shot_model",
            method_label="Zero-Shot Model",
            dataset_version="replay-v1",
            dataset_sha256=ds_sha,
            provider="openai",
            model_id="gpt-5",
            authors=("wenqingyu",),
            created_utc=datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
        )


def test_counterfactuals_starter_harness_and_coherence() -> None:
    p4 = _sample_packet("4h")
    p24 = _sample_packet("24h")
    harness = OpenStarterHarness(adapter=None)
    f4 = harness.predict(p4)
    f24 = harness.predict(p24)

    suite = generate_perturbation_suite([p4])
    cf_preds = {case.case_id: harness.predict(case.perturbed_packet) for case in suite}
    cf_res = evaluate_counterfactual_sensitivity({p4.packet_id: f4}, suite, cf_preds)
    assert cf_res.pass_rate >= 0.80

    coh = compute_horizon_coherence(
        [f4],
        [f24],
        {p4.packet_id: p4, p24.packet_id: p24},
        bss_4h=0.12,
        bss_24h=0.10,
        pair_key_by_packet_id={p4.packet_id: "step_001", p24.packet_id: "step_001"},
    )
    assert coh.n_pairs == 1
    assert coh.hazard_monotonicity_rate == 1.0
    assert coh.no_contradiction_rate == 1.0


def test_economic_utility_and_pareto_frontier() -> None:
    pkt = _sample_packet("4h")
    fc_stress = RegimeForecast(
        packet_id=pkt.packet_id,
        track_id="crypto-24x7",
        as_of_utc=pkt.as_of_utc,
        emitted_at_utc=pkt.as_of_utc + timedelta(seconds=1),
        system_version="test",
        horizon="4h",
        regime_state="STRESS_LIQUIDITY",
        state_probabilities={
            "STRESS_LIQUIDITY": 0.90,
            "QUIET_ILLIQUID": 0.02,
            "DISPERSION_IDIO": 0.02,
            "TREND_ORDERLY": 0.03,
            "RANGE_ACTIVE": 0.03,
        },
        transition_hazard=0.7,
        directional_tilt=0.0,
        epistemic_uncertainty=0.2,
        semantic_factors=SemanticFactorVector(
            macro_surprise_shock=0.0,
            liquidity_stress=0.9,
            catalyst_repricing_risk=0.7,
            cross_asset_contagion=0.5,
            narrative_crowding=0.0,
            catalyst_tag="none",
        ),
        causal_rationale=("[sig:rv_z] Stress warning reduces exposure cleanly.",),
        skeptic_rebuttal="Market volatility could compress if liquidity restores rapidly.",
        telemetry=TelemetryRecord(
            prompt_tokens=200, completion_tokens=80, latency_ms=120.0, cost_usd=0.002
        ),
    )
    fc_trend = fc_stress.model_copy(
        update={
            "regime_state": "TREND_ORDERLY",
            "state_probabilities": {
                "STRESS_LIQUIDITY": 0.02,
                "QUIET_ILLIQUID": 0.03,
                "DISPERSION_IDIO": 0.05,
                "TREND_ORDERLY": 0.85,
                "RANGE_ACTIVE": 0.05,
            },
        }
    )

    wins = [
        EconomicWindowInput(pkt.packet_id, "crypto-24x7", "4h", -0.04, 0.01, "STRESS_LIQUIDITY"),
        EconomicWindowInput(pkt.packet_id, "crypto-24x7", "4h", 0.03, 0.01, "TREND_ORDERLY"),
        EconomicWindowInput(pkt.packet_id, "crypto-24x7", "4h", -0.03, 0.01, "STRESS_LIQUIDITY"),
        EconomicWindowInput(pkt.packet_id, "crypto-24x7", "4h", 0.025, 0.01, "TREND_ORDERLY"),
    ]
    econ = compute_economic_utility([fc_stress, fc_trend, fc_stress, fc_trend], wins)
    assert econ.drawdown_reduction_pct > 50.0
    assert econ.tail_loss_avoidance_pct > 80.0

    pstats = compute_pareto_stats([fc_stress, fc_trend])
    assert pstats.cost_per_1k_usd == pytest.approx(2.0)
    frontier = mark_pareto_frontier(
        [
            ("a", 65.0, 2.0, 100.0),
            ("b", 60.0, 4.0, 150.0),  # strictly dominated by a
            ("c", 58.0, 0.0, 2.0),  # cheaper & faster -> non-dominated
        ]
    )
    assert frontier == {"a", "c"}
