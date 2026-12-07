"""Tests for modular-stride spaced batching, checkpoint resume, and local CLI adapters."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from regimebench.adapters.batching import (
    BatchItem,
    CheckpointStore,
    assert_batches_non_overlapping,
    build_batch_prompt,
    build_spaced_batches,
    parse_batch_response,
    run_resumable_batched_eval,
)
from regimebench.adapters.cli_adapters import ClaudeCLIAdapter, CodexCLIAdapter
from regimebench.adapters.llm import RateLimitError
from regimebench.corpus import load_sealed_corpus
from regimebench.schemas import TelemetryRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
REPLAY_DIR = REPO_ROOT / "datasets" / "replay-v1"


def test_spaced_batches_non_overlapping_on_replay_v1() -> None:
    if not (REPLAY_DIR / "manifest.json").exists():
        pytest.skip("Replay-v1 corpus not present")
    corpus = load_sealed_corpus(REPLAY_DIR, verify_hashes=True)
    batches = build_spaced_batches(
        corpus,
        tracks=("crypto-24x7", "tokenized-stocks"),
        horizons=("4h", "24h"),
        batch_size=10,
        include_cf=True,
    )
    assert len(batches) == 106
    test_batches = [b for b in batches if b[0].scope == "test"]
    cf_batches = [b for b in batches if b[0].scope == "cf"]
    assert len(test_batches) == 96
    assert len(cf_batches) == 10
    assert all(len(b) == 10 for b in batches)
    assert_batches_non_overlapping(batches, min_slice_step_gap=96)


def test_checkpoint_store_and_partial_batch_retry(tmp_path: Path) -> None:
    if not (REPLAY_DIR / "manifest.json").exists():
        pytest.skip("Replay-v1 corpus not present")
    corpus = load_sealed_corpus(REPLAY_DIR, verify_hashes=True)
    subset_windows = corpus.slice_windows("crypto-24x7", "4h", "test")[:4]
    items = [
        BatchItem(
            item_id=w.packet.packet_id, scope="test", packet=w.packet, slice_tag="c:4h", seq_pos=i
        )
        for i, w in enumerate(subset_windows)
    ]

    sys_p, user_p = build_batch_prompt(items, mode="fair")
    assert "Regime Taxonomy" in sys_p
    assert str(len(items)) in user_p

    # Return only 3 of 4 in batch response to exercise partial-missing retry handling
    payload = {
        "forecasts": [
            {
                "item_id": it.item_id,
                "state_probabilities": {
                    "STRESS_LIQUIDITY": 0.25,
                    "QUIET_ILLIQUID": 0.25,
                    "DISPERSION_IDIO": 0.15,
                    "TREND_ORDERLY": 0.15,
                    "RANGE_ACTIVE": 0.20,
                },
                "transition_hazard": 0.35,
                "directional_tilt": 0.0,
                "epistemic_uncertainty": 0.5,
                "catalyst_tag": "none",
                "causal_rationale": ["[sig:rv_z] Synthetic response."],
                "skeptic_rebuttal": "Alternative regimes remain plausible if realized vol shifts sharply.",
            }
            for it in items[:3]
        ]
    }
    parsed, missing = parse_batch_response(
        json.dumps(payload),
        items,
        system_version="test-batch",
        total_telemetry=TelemetryRecord(
            prompt_tokens=400, completion_tokens=200, latency_ms=100.0, cost_usd=0.04
        ),
    )
    assert len(parsed) == 3
    assert [m.item_id for m in missing] == [items[3].item_id]

    ckpt_path = tmp_path / "checkpoint.jsonl"
    store = CheckpointStore(ckpt_path)
    store.append_many(items[:3], parsed)
    t_loaded, cf_loaded = store.load()
    assert len(t_loaded) == 3
    assert not cf_loaded


def test_claude_and_codex_cli_adapters_mocked_and_resumable(tmp_path: Path) -> None:
    if not (REPLAY_DIR / "manifest.json").exists():
        pytest.skip("Replay-v1 corpus not present")
    corpus = load_sealed_corpus(REPLAY_DIR, verify_hashes=True)
    pkt = corpus.slice_windows("crypto-24x7", "4h", "test")[0].packet

    single_body = json.dumps(
        {
            "state_probabilities": {
                "STRESS_LIQUIDITY": 0.20,
                "QUIET_ILLIQUID": 0.30,
                "DISPERSION_IDIO": 0.10,
                "TREND_ORDERLY": 0.15,
                "RANGE_ACTIVE": 0.25,
            },
            "transition_hazard": 0.32,
            "directional_tilt": 0.05,
            "epistemic_uncertainty": 0.45,
            "catalyst_tag": "none",
            "causal_rationale": ["[sig:rv_z] Moderate realized volatility profile."],
            "skeptic_rebuttal": "Volatility jump or liquidity crunch could invalidate calm prior rapidly.",
        }
    )

    claude_env = json.dumps(
        {
            "is_error": False,
            "result": single_body,
            "total_cost_usd": 0.0021,
            "duration_ms": 1450,
            "usage": {"input_tokens": 50, "cache_read_input_tokens": 300, "output_tokens": 90},
            "modelUsage": {"claude-sonnet-5-5": {"costUSD": 0.0021}},
        }
    )
    with patch("regimebench.adapters.cli_adapters.subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(
            args=["claude"], returncode=0, stdout=claude_env, stderr=""
        )
        fc = ClaudeCLIAdapter(model_id="sonnet").predict(pkt)
        assert fc.telemetry.cost_usd == pytest.approx(0.0021)
        assert "claude-sonnet-5-5" in fc.system_version

    codex_jsonl = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "t1"}),
            json.dumps(
                {"type": "item.completed", "item": {"type": "agent_message", "text": single_body}}
            ),
            json.dumps(
                {"type": "turn.completed", "usage": {"input_tokens": 400, "output_tokens": 100}}
            ),
        ]
    )
    with patch("regimebench.adapters.cli_adapters.subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(
            args=["codex"], returncode=0, stdout=codex_jsonl, stderr=""
        )
        fc2 = CodexCLIAdapter(model_id="gpt-6-luna").predict(pkt)
        assert fc2.telemetry.prompt_tokens == 400

    with patch("regimebench.adapters.cli_adapters.subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(
            args=["claude"], returncode=1, stdout="You hit your 5-hour limit", stderr=""
        )
        with pytest.raises(RateLimitError):
            ClaudeCLIAdapter(model_id="sonnet").predict(pkt)

    # Verify resumable runner skips pre-populated items cleanly
    ckpt = tmp_path / "res.jsonl"
    calls: list[str] = []

    def _single(p):  # type: ignore[no-untyped-def]
        calls.append(p.packet_id)
        return ClaudeCLIAdapter(model_id="sonnet").predict(p)

    # First run with batch_size=1 over crypto-24x7 4h (mocked), then resume
    sub_corpus = load_sealed_corpus(REPLAY_DIR, verify_hashes=True)
    sub_pkts = [w.packet for w in sub_corpus.slice_windows("crypto-24x7", "4h", "test")[:2]]
    with patch("regimebench.adapters.cli_adapters.subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(
            args=["claude"], returncode=0, stdout=claude_env, stderr=""
        )
        CheckpointStore(ckpt).append_many(
            [BatchItem(item_id=sub_pkts[0].packet_id, scope="test", packet=sub_pkts[0])],
            {sub_pkts[0].packet_id: ClaudeCLIAdapter(model_id="sonnet").predict(sub_pkts[0])},
        )
        t_out, _ = run_resumable_batched_eval(
            corpus=sub_corpus,
            tracks=("crypto-24x7",),
            horizons=("4h",),
            checkpoint_path=ckpt,
            predict_single=_single,
            batch_size=1,
            concurrency=2,
            include_cf=False,
            resume=True,
        )
        assert len(t_out) == 240
        assert sub_pkts[0].packet_id not in calls
        assert len(calls) == 239
