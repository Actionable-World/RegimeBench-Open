"""Offline mocked HTTP tests for `mlx`, `ollama`, `google`, and `openrouter` adapters."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from regimebench.adapters.llm import HTTPForecastAdapter, build_adapter, estimate_cost
from regimebench.deidentify import deidentify_packet
from regimebench.harnesses.hybrid_harness import OpenHybridHarness
from regimebench.schemas import MarketPacket, audit_gate_a


def _local_packet() -> MarketPacket:
    raw = MarketPacket.build(
        track_id="crypto-24x7",
        as_of_utc=datetime(2026, 9, 1, 12, 0, tzinfo=UTC),
        horizon="4h",
        universe=("BTC", "ETH", "SOL"),
        market_microstructure={
            "rv_z": 0.45,
            "max_ret_sigma": 1.2,
            "path_efficiency": 0.32,
            "disp_z": 0.10,
            "sync": 0.60,
            "range_cost_ratio": 4.8,
            "past_4h_ret_bps": 18.0,
            "event_jump": False,
            "prev_settled_state": "RANGE_ACTIVE",
        },
        structured_exogenous={
            "session_bucket": "us_hours",
            "dvol_c1_z": 0.15,
            "funding_z": 0.25,
            "imminent_macro_4h": False,
            "imminent_macro_24h": False,
        },
    )
    return deidentify_packet(raw).packet


def _forecast_json() -> dict[str, Any]:
    return {
        "state_probabilities": {
            "STRESS_LIQUIDITY": 0.10,
            "QUIET_ILLIQUID": 0.12,
            "DISPERSION_IDIO": 0.08,
            "TREND_ORDERLY": 0.22,
            "RANGE_ACTIVE": 0.48,
        },
        "transition_hazard": 0.34,
        "directional_tilt": 0.10,
        "epistemic_uncertainty": 0.28,
        "catalyst_tag": "none",
        "causal_rationale": [
            "[sig:rv_z] Moderate realized volatility supports active two-way range rotation."
        ],
        "skeptic_rebuttal": "Unexpected funding dislocation or macro surprise could trigger stress.",
    }


def _install_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
    captured: list[dict[str, Any]],
) -> None:
    real_client = httpx.Client

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "json": body,
            }
        )
        payload = _forecast_json()
        if "generativelanguage.googleapis.com" in str(request.url):
            resp_json: dict[str, Any] = {
                "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}],
                "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 120},
            }
        else:
            resp_json = {
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 120},
            }
        return httpx.Response(status_code=200, json=resp_json, request=request)

    def _client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _client_factory)


@pytest.mark.parametrize(
    ("provider", "env_key", "env_val", "base_url", "model_id", "expected_url", "expected_auth"),
    [
        (
            "mlx",
            "MLX_API_KEY",
            "mlx-secret",
            "http://127.0.0.1:8080/v1/chat/completions",
            "mlx-community/Qwen3.5-32B-4bit",
            "http://127.0.0.1:8080/v1/chat/completions",
            "Bearer mlx-secret",
        ),
        (
            "ollama",
            "OLLAMA_HOST",
            "http://127.0.0.1:11434",
            None,
            "qwen3.5:32b",
            "http://127.0.0.1:11434/v1/chat/completions",
            "Bearer ollama",
        ),
        (
            "openrouter",
            "OPENROUTER_API_KEY",
            "sk-or-test",
            None,
            "deepseek/deepseek-chat",
            "https://openrouter.ai/api/v1/chat/completions",
            "Bearer sk-or-test",
        ),
        (
            "google",
            "GEMINI_API_KEY",
            "gm-test-key",
            None,
            "gemini-4-flash",
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-flash:generateContent?key=gm-test-key",
            None,
        ),
    ],
)
def test_http_adapters_transport_and_gate_a(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    env_key: str,
    env_val: str,
    base_url: str | None,
    model_id: str,
    expected_url: str,
    expected_auth: str | None,
) -> None:
    """Verify endpoint resolution, headers, payload parsing, and Gate A validity across providers."""
    monkeypatch.setenv(env_key, env_val)
    captured: list[dict[str, Any]] = []
    _install_mock_transport(monkeypatch, captured)

    adapter = build_adapter(
        provider,
        model_id=model_id,
        prompt_mode="fair",
        base_url=base_url,
    )
    assert isinstance(adapter, HTTPForecastAdapter)

    pkt = _local_packet()
    fc = adapter.predict(pkt)

    assert len(captured) == 1
    assert captured[0]["url"] == expected_url
    if expected_auth is not None:
        assert captured[0]["headers"]["authorization"] == expected_auth
    else:
        assert "system_instruction" in captured[0]["json"]

    assert fc.regime_state == "RANGE_ACTIVE"
    assert abs(sum(fc.state_probabilities.values()) - 1.0) < 1e-9
    assert audit_gate_a(pkt, fc, max_latency_seconds=None).passed is True
    assert fc.telemetry.cost_usd == pytest.approx(round(estimate_cost(model_id, 500, 120), 6))


def test_mlx_env_host_and_hybrid_harness_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `MLX_HOST` custom host resolution and `OpenHybridHarness` wiring without API keys."""
    monkeypatch.delenv("MLX_API_KEY", raising=False)
    monkeypatch.setenv("MLX_HOST", "http://127.0.0.1:9090/")
    captured: list[dict[str, Any]] = []
    _install_mock_transport(monkeypatch, captured)

    adapter = build_adapter("mlx", model_id="mlx-community/Qwen3.8-8B", prompt_mode="fair")
    harness = OpenHybridHarness(adapter=adapter)
    pkt = _local_packet()
    fc = harness.predict(pkt)

    assert captured[0]["url"] == "http://127.0.0.1:9090/v1/chat/completions"
    assert captured[0]["headers"]["authorization"] == "Bearer mlx"
    assert fc.system_version.startswith("open-hybrid-")
    assert audit_gate_a(pkt, fc, max_latency_seconds=None).passed is True


@pytest.mark.parametrize(
    ("provider", "env_var"),
    [
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
        ("google", "GEMINI_API_KEY"),
    ],
)
def test_cloud_adapters_require_api_keys(
    monkeypatch: pytest.MonkeyPatch, provider: str, env_var: str
) -> None:
    """Cloud providers fail closed when credentials are missing (unlike local `mlx`/`ollama`)."""
    monkeypatch.delenv(env_var, raising=False)
    with pytest.raises(RuntimeError, match=env_var):
        build_adapter(provider, model_id="test-model")
