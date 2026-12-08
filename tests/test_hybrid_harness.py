"""Tests for OpenHybridHarness latency-tiered routing, Gate A citation safety, and v0.3 exports."""

from __future__ import annotations

import json
import re
from pathlib import Path

from regimebench.collectors.hyperliquid import DEFAULT_COMMODITY_FX_SYMBOLS
from regimebench.corpus import load_sealed_corpus
from regimebench.evaluation import score_submission
from regimebench.harnesses import OpenHybridHarness
from regimebench.schemas import CITATION_RE, SubmissionMetadata, TelemetryRecord
from regimebench.taxonomy import REGIME_STATES

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockHybridAdapter:
    """Offline mock adapter verifying prompt structure, horizon routing, and citation sanitization."""

    def __init__(self) -> None:
        self.model_id = "mock-hybrid-llm"
        self.called_item_horizons: list[str] = []

    def invoke_prompts(self, system: str, user: str) -> tuple[str, TelemetryRecord]:
        assert "statistical_prior" in system
        tel = TelemetryRecord(
            prompt_tokens=100, completion_tokens=50, latency_ms=12.0, cost_usd=0.0
        )
        if '"forecasts"' in user:
            item_ids = re.findall(r'"item_id":\s*"([^"]+)"', user)
            hzs = re.findall(r'"horizon":\s*"([^"]+)"', user)
            self.called_item_horizons.extend(hzs)
            forecasts = []
            for iid in item_ids:
                forecasts.append(
                    {
                        "item_id": iid,
                        "state_probabilities": {
                            "STRESS_LIQUIDITY": 0.25,
                            "QUIET_ILLIQUID": 0.30,
                            "DISPERSION_IDIO": 0.10,
                            "TREND_ORDERLY": 0.10,
                            "RANGE_ACTIVE": 0.25,
                        },
                        "transition_hazard": 0.45,
                        "directional_tilt": 0.0,
                        "epistemic_uncertainty": 0.35,
                        "catalyst_tag": "none",
                        # Intentionally emit non-citable prior handle to exercise sanitization
                        "causal_rationale": [
                            "[sig:statistical_prior] Mock synthesis anchored to statistical prior."
                        ],
                        "skeptic_rebuttal": "Alternative regime state remains plausible on vol jump.",
                    }
                )
            return json.dumps({"forecasts": forecasts}), tel

        m_hz = re.search(r'"horizon":\s*"([^"]+)"', user)
        if m_hz:
            self.called_item_horizons.append(m_hz.group(1))
        single = {
            "state_probabilities": {s: 0.20 for s in REGIME_STATES},
            "transition_hazard": 0.45,
            "directional_tilt": 0.0,
            "epistemic_uncertainty": 0.40,
            "catalyst_tag": "none",
            "causal_rationale": ["[sig:prior_probs] Single-item mock synthesis."],
            "skeptic_rebuttal": "Alternative regime transitions remain plausible on flow reversal.",
        }
        return json.dumps(single), tel


def test_open_hybrid_harness_tiered_micro_routing_and_gate_a(tmp_path: Path) -> None:
    """5m/30m route sub-ms without LLM calls; 1h calls LLM cleanly with 100% Gate A citations."""
    micro_dir = REPO_ROOT / "datasets" / "replay-micro-v1"
    corpus = load_sealed_corpus(micro_dir)
    mock_adp = _MockHybridAdapter()
    harness = OpenHybridHarness(adapter=mock_adp)

    fcs, cf_fcs = harness.evaluate_corpus(
        corpus=corpus,
        tracks=("crypto-24x7",),
        horizons=("5m", "30m", "1h"),
        checkpoint_path=tmp_path / "ckpt.jsonl",
        batch_size=10,
        concurrency=2,
        include_cf=True,
        resume=False,
    )

    assert len(fcs) == 600  # 240 (5m) + 240 (30m) + 120 (1h) for crypto-24x7
    assert len(cf_fcs) == 75
    assert set(mock_adp.called_item_horizons) == {"1h"}

    for w in corpus.windows:
        if w.split == "test" and w.track_id == "crypto-24x7":
            fc = fcs[w.packet.packet_id]
            if w.horizon in ("5m", "30m"):
                assert fc.telemetry.latency_ms < 200.0
            valid = w.packet.valid_signal_ids()
            for bullet in fc.causal_rationale:
                cites = CITATION_RE.findall(bullet)
                assert cites and all(c in valid for c in cites)


def test_open_hybrid_harness_deterministic_replay_v1_and_commodity_symbols() -> None:
    """Deterministic mode works cleanly without an adapter and v0.3 commodity constants exist."""
    assert len(DEFAULT_COMMODITY_FX_SYMBOLS) >= 5
    assert "xyz:GOLD" in DEFAULT_COMMODITY_FX_SYMBOLS

    replay_dir = REPO_ROOT / "datasets" / "replay-v1"
    corpus = load_sealed_corpus(replay_dir)
    harness = OpenHybridHarness(adapter=None)
    fcs, cf_fcs = harness.evaluate_corpus(
        corpus=corpus,
        tracks=("crypto-24x7", "tokenized-stocks"),
        horizons=("4h", "24h"),
        checkpoint_path=None,
        include_cf=True,
        resume=False,
    )
    meta = SubmissionMetadata(
        submission_id="test_open_hybrid_det",
        name="Open Hybrid Deterministic",
        category="agent_harness",
        method_type="open_harness",
        method_label="Open Agent Harness",
        dataset_version=corpus.manifest.dataset_version,
        dataset_sha256=corpus.manifest.dataset_sha256,
        provider="builtin",
        model_id="hybrid-det",
        open_weights=True,
        open_harness=True,
        authors=("Thomas", "Sean"),
        created_utc=corpus.manifest.created_utc,
    )
    sc = score_submission(
        metadata=meta,
        corpus=corpus,
        forecasts_by_packet_id=fcs,
        cf_forecasts_by_case_id=cf_fcs,
        n_boot=100,
    )
    assert sc.gate_a_pass_rate == 1.0
    assert sc.composite_regime_index > 55.33
