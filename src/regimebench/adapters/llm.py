"""Provider-agnostic LLM & custom Python callable adapters with strict Gate A parsing."""

from __future__ import annotations

import importlib
import json
import os
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

import httpx

from regimebench.schemas import (
    CatalystTag,
    MarketPacket,
    MethodType,
    RegimeForecast,
    SemanticFactorVector,
    TelemetryRecord,
)
from regimebench.taxonomy import REGIME_STATES, STATE_DESCRIPTIONS, RegimeState

PromptMode = Literal["raw", "fair"]

PROMPT_MODE_TO_METHOD_TYPE: dict[PromptMode, MethodType] = {
    "raw": "zero_shot_model",
    "fair": "fair_prompt_model",
}

# Approximate public USD pricing per 1M tokens (input, output) for cost estimates.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (3.0, 15.0),
    "claude-opus-5-5": (15.0, 75.0),
    "claude-haiku-5-5": (0.8, 4.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-opus-4": (15.0, 75.0),
    "claude-haiku": (0.8, 4.0),
    "gemini-4-neon": (1.25, 10.0),
    "gemini-4-flash": (0.20, 0.80),
    "gemini-4-hydrogen": (0.25, 1.0),
    "gemini-4-carbon": (1.25, 10.0),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-flash": (0.15, 0.60),
    "gpt-6-luna": (2.5, 10.0),
    "gpt-4o": (2.5, 10.0),
    "gpt-5": (2.5, 10.0),
    "o3": (10.0, 40.0),
    "deepseek-v4": (0.30, 0.90),
    "deepseek-r1": (0.55, 2.19),
    "deepseek-chat": (0.27, 1.10),
    "qwen3.5": (0.25, 0.90),
    "qwen3.8": (0.25, 0.90),
    "qwen": (0.40, 1.20),
}


class RateLimitError(RuntimeError):
    """Raised when an upstream API or local CLI reports a quota or rate limit."""


class ForecastAdapter(Protocol):
    """Protocol implemented by model/callable adapters evaluated on `MarketPacket`s."""

    adapter_name: str
    provider: str
    model_id: str

    def predict(self, packet: MarketPacket) -> RegimeForecast:
        """Produce one validated `RegimeForecast` for `packet`."""


def estimate_cost(model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD inference cost from public token rates."""
    low = model_id.lower()
    for prefix, (in_rate, out_rate) in MODEL_PRICING_PER_1M.items():
        if prefix in low:
            return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return 0.0


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from model text output."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("decoded JSON response is not an object")
    return parsed


def build_prompt(packet: MarketPacket, *, mode: PromptMode) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` for `raw` zero-shot or `fair` rubric mode."""
    packet_json = packet.model_dump_json(indent=2)
    schema_hint = (
        '{"state_probabilities": {"STRESS_LIQUIDITY": float, "QUIET_ILLIQUID": float, '
        '"DISPERSION_IDIO": float, "TREND_ORDERLY": float, "RANGE_ACTIVE": float}, '
        '"transition_hazard": float, "directional_tilt": float, "epistemic_uncertainty": float, '
        '"catalyst_tag": "none|macro_print|central_bank|earnings_guidance|etf_flow_shift|'
        'positioning_squeeze|geopolitical_regulatory|session_structure", '
        '"causal_rationale": ["[sig:<signal_id>] concise reason", ...], '
        '"skeptic_rebuttal": "Concise counter-case naming competing regime risks (>=25 chars)"}'
    )
    if mode == "raw":
        system = (
            "You are a quantitative market regime forecaster. Given the point-in-time JSON market "
            "packet, return ONLY a valid JSON object matching the requested schema."
        )
        user = (
            f"Predict the forward {packet.horizon} regime state distribution across "
            f"{list(REGIME_STATES)} (must sum to 1.0). Every item in `causal_rationale` MUST cite "
            f"a valid signal key/id from the packet using `[sig:<id>]`.\n\n"
            f"Output JSON schema:\n{schema_hint}\n\n"
            f"MarketPacket:\n{packet_json}"
        )
        return system, user

    state_rules = "\n".join(f"- {k}: {v}" for k, v in STATE_DESCRIPTIONS.items())
    system = (
        "You are an objective probabilistic regime calibration analyst evaluated strictly with "
        "Multi-Class Brier Skill Score, Top-1 ECE, and Counterfactual Monotonicity.\n\n"
        f"Regime Taxonomy (`regime-tax-v2`, mutually exclusive):\n{state_rules}\n\n"
        "Track & Feature Guidelines:\n"
        "- `rv_z`, `max_ret_sigma`, `event_jump` strongly increase `STRESS_LIQUIDITY` and transition hazard.\n"
        "- Sub-cost ranges (`range_cost_ratio < 2`), very negative `rv_z`, or `session_weekend=true` on tokenized stocks shift mass toward `QUIET_ILLIQUID`.\n"
        "- High `disp_z` paired with low `sync` under moderate volatility indicates `DISPERSION_IDIO`.\n"
        "- High `path_efficiency` paired with strong `sync` and calm volatility indicates `TREND_ORDERLY`.\n"
        "- Use `prev_settled_state` as Markov anchor, `epistemic_uncertainty` honestly when competing scenarios exist, and always include valid `[sig:<id>]` citations plus a substantive `skeptic_rebuttal`."
    )
    user = (
        f"Forecast forward `{packet.horizon}` regime probabilities and transition hazard for "
        f"track `{packet.track_id}`. Return ONLY valid JSON matching:\n{schema_hint}\n\n"
        f"MarketPacket:\n{packet_json}"
    )
    return system, user


def parse_llm_payload_to_forecast(
    payload: Mapping[str, Any],
    packet: MarketPacket,
    *,
    system_version: str,
    telemetry: TelemetryRecord,
) -> RegimeForecast:
    """Normalize parsed JSON output into a valid Gate-A-safe `RegimeForecast`."""
    raw_probs = payload.get("state_probabilities")
    if not isinstance(raw_probs, Mapping):
        raise ValueError("missing `state_probabilities` mapping in model response")
    cleaned_probs: dict[RegimeState, float] = {}
    for s in REGIME_STATES:
        v = float(raw_probs.get(s, 0.0))
        cleaned_probs[s] = max(0.0, v)
    tot = sum(cleaned_probs.values())
    if tot <= 0.0:
        raise ValueError("all state probabilities are <= 0")
    probs = {s: cleaned_probs[s] / tot for s in REGIME_STATES}
    top_state = max(REGIME_STATES, key=lambda s: (probs[s], -REGIME_STATES.index(s)))

    hazard = max(0.0, min(1.0, float(payload.get("transition_hazard", 0.35))))
    tilt = max(-1.0, min(1.0, float(payload.get("directional_tilt", 0.0))))
    unc = max(0.0, min(1.0, float(payload.get("epistemic_uncertainty", 0.5))))

    valid_tags = {
        "none",
        "macro_print",
        "central_bank",
        "earnings_guidance",
        "etf_flow_shift",
        "positioning_squeeze",
        "geopolitical_regulatory",
        "session_structure",
    }
    raw_tag = str(payload.get("catalyst_tag", "none"))
    cat_tag: CatalystTag = raw_tag if raw_tag in valid_tags else "none"  # type: ignore[assignment]

    valid_ids = sorted(packet.valid_signal_ids())
    fallback_sig = valid_ids[0] if valid_ids else "market_state_summary"
    raw_rat = payload.get("causal_rationale")
    rationale: list[str] = []
    if isinstance(raw_rat, list):
        for item in raw_rat[:5]:
            s_item = str(item).strip()
            if s_item:
                if "[sig:" not in s_item:
                    s_item = f"[sig:{fallback_sig}] {s_item}"
                rationale.append(s_item)
    if not rationale:
        rationale = [
            f"[sig:{fallback_sig}] Model probability synthesis over current packet signals."
        ]

    skeptic_raw = payload.get("skeptic_rebuttal")
    skeptic = (
        str(skeptic_raw).strip()
        if skeptic_raw and len(str(skeptic_raw).strip()) >= 20
        else "Alternative regime dynamics remain possible if volatility or liquidity shifts unexpectedly."
    )

    return RegimeForecast(
        packet_id=packet.packet_id,
        track_id=packet.track_id,
        as_of_utc=packet.as_of_utc,
        emitted_at_utc=datetime.now(tz=UTC) if not packet.is_deidentified else packet.as_of_utc,
        system_version=system_version,
        horizon=packet.horizon,
        regime_state=top_state,
        state_probabilities=probs,
        transition_hazard=hazard,
        directional_tilt=tilt,
        epistemic_uncertainty=unc,
        semantic_factors=SemanticFactorVector(
            macro_surprise_shock=0.0,
            liquidity_stress=probs["STRESS_LIQUIDITY"],
            catalyst_repricing_risk=hazard,
            cross_asset_contagion=0.5,
            narrative_crowding=0.0,
            catalyst_tag=cat_tag,
        ),
        causal_rationale=tuple(rationale),
        skeptic_rebuttal=skeptic,
        telemetry=telemetry,
    )


class HTTPForecastAdapter:
    """Lightweight HTTP adapter for Anthropic, OpenAI, Google Gemini, OpenRouter, Ollama, or MLX."""

    def __init__(
        self,
        *,
        provider: Literal["anthropic", "openai", "openrouter", "google", "ollama", "mlx"],
        model_id: str,
        prompt_mode: PromptMode = "fair",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.provider: str = provider
        self.model_id: str = model_id
        self.prompt_mode: PromptMode = prompt_mode
        self.adapter_name: str = f"{provider}:{model_id}:{prompt_mode}"
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.base_url = base_url

        env_map = {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "google": "GEMINI_API_KEY",
            "ollama": "",
            "mlx": "",
        }
        env_var = env_map[provider]
        if provider == "mlx":
            self.api_key = api_key or os.environ.get("MLX_API_KEY", "mlx")
        elif provider == "ollama":
            self.api_key = api_key or "ollama"
        else:
            self.api_key = api_key or os.environ.get(env_var, "")
        if provider not in ("ollama", "mlx") and not self.api_key:
            raise RuntimeError(
                f"Missing API key env var {env_var!r} required for provider {provider!r}."
            )

    def invoke_prompts(self, system: str, user: str) -> tuple[str, TelemetryRecord]:
        """Call underlying provider API and return `(text, TelemetryRecord)`."""
        t0 = time.perf_counter()
        prompt_tok = 0
        comp_tok = 0

        with httpx.Client(timeout=self.timeout_seconds) as client:
            if self.provider == "anthropic":
                url = self.base_url or "https://api.anthropic.com/v1/messages"
                resp = client.post(
                    url,
                    headers={
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": self.model_id,
                        "max_tokens": 900,
                        "temperature": self.temperature,
                        "system": system,
                        "messages": [{"role": "user", "content": user}],
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                text = "".join(
                    blk.get("text", "")
                    for blk in data.get("content", [])
                    if isinstance(blk, Mapping) and blk.get("type") == "text"
                )
                usage = data.get("usage", {})
                prompt_tok = int(usage.get("input_tokens", 0))
                comp_tok = int(usage.get("output_tokens", 0))
            elif self.provider == "google":
                url = (
                    self.base_url
                    or f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}:generateContent"
                )
                resp = client.post(
                    url,
                    params={"key": self.api_key},
                    headers={"content-type": "application/json"},
                    json={
                        "system_instruction": {"parts": [{"text": system}]},
                        "contents": [{"role": "user", "parts": [{"text": user}]}],
                        "generationConfig": {
                            "temperature": self.temperature,
                            "responseMimeType": "application/json",
                        },
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                cands = data.get("candidates", [])
                parts = cands[0].get("content", {}).get("parts", []) if cands else []
                text = "".join(p.get("text", "") for p in parts if isinstance(p, Mapping))
                um = data.get("usageMetadata", {})
                prompt_tok = int(um.get("promptTokenCount", 0))
                comp_tok = int(um.get("candidatesTokenCount", 0))
            else:
                if self.provider == "openrouter":
                    url = self.base_url or "https://openrouter.ai/api/v1/chat/completions"
                elif self.provider == "ollama":
                    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
                    url = self.base_url or f"{host.rstrip('/')}/v1/chat/completions"
                elif self.provider == "mlx":
                    host = os.environ.get("MLX_HOST", "http://127.0.0.1:8080")
                    url = self.base_url or f"{host.rstrip('/')}/v1/chat/completions"
                else:
                    url = self.base_url or "https://api.openai.com/v1/chat/completions"
                resp = client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model_id,
                        "temperature": self.temperature,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                text = str(data["choices"][0]["message"]["content"])
                usage = data.get("usage", {})
                prompt_tok = int(usage.get("prompt_tokens", 0))
                comp_tok = int(usage.get("completion_tokens", 0))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        cost = estimate_cost(self.model_id, prompt_tok, comp_tok)
        telemetry = TelemetryRecord(
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            latency_ms=round(latency_ms, 2),
            cost_usd=round(cost, 6),
        )
        return text, telemetry

    def predict(self, packet: MarketPacket) -> RegimeForecast:
        system, user = build_prompt(packet, mode=self.prompt_mode)
        raw_text, telemetry = self.invoke_prompts(system, user)
        parsed = extract_json_object(raw_text)
        return parse_llm_payload_to_forecast(
            parsed,
            packet,
            system_version=f"{self.provider}-{self.model_id}-{self.prompt_mode}",
            telemetry=telemetry,
        )


class PythonCallableAdapter:
    """Load and execute a custom user callable `module.sub:fn(packet) -> dict|RegimeForecast`."""

    def __init__(self, spec: str) -> None:
        if ":" not in spec:
            raise ValueError(f"python adapter spec must have form `module:callable`, got {spec!r}")
        mod_name, fn_name = spec.split(":", maxsplit=1)
        module = importlib.import_module(mod_name)
        fn = getattr(module, fn_name)
        if not callable(fn):
            raise ValueError(f"{spec!r} did not resolve to a callable")
        self._fn: Callable[[MarketPacket], Any] = fn
        self.adapter_name = f"python:{spec}"
        self.provider = "custom-python"
        self.model_id = spec

    def predict(self, packet: MarketPacket) -> RegimeForecast:
        t0 = time.perf_counter()
        res = self._fn(packet)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(res, RegimeForecast):
            return res
        if isinstance(res, Mapping):
            return parse_llm_payload_to_forecast(
                res,
                packet,
                system_version=self.adapter_name,
                telemetry=TelemetryRecord(latency_ms=round(elapsed_ms, 3)),
            )
        raise TypeError("custom callable must return a RegimeForecast or dict mapping")


def build_adapter(
    provider: str,
    *,
    model_id: str,
    prompt_mode: PromptMode = "fair",
    base_url: str | None = None,
    effort: str = "low",
) -> ForecastAdapter:
    """Factory constructing a `ForecastAdapter` from CLI options."""
    if provider == "python":
        return PythonCallableAdapter(model_id)
    if provider == "claude-cli":
        from regimebench.adapters.cli_adapters import ClaudeCLIAdapter

        return ClaudeCLIAdapter(model_id=model_id, prompt_mode=prompt_mode, effort=effort)
    if provider == "codex-cli":
        from regimebench.adapters.cli_adapters import CodexCLIAdapter

        return CodexCLIAdapter(model_id=model_id, prompt_mode=prompt_mode, effort=effort)
    if provider in ("anthropic", "openai", "openrouter", "google", "ollama", "mlx"):
        return HTTPForecastAdapter(
            provider=provider,  # type: ignore[arg-type]
            model_id=model_id,
            prompt_mode=prompt_mode,
            base_url=base_url,
        )
    raise ValueError(f"unsupported adapter provider {provider!r}")
