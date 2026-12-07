"""Resumable headless adapters for local authenticated `claude` and `codex` CLIs."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from regimebench.adapters.batching import BatchItem, build_batch_prompt, parse_batch_response
from regimebench.adapters.llm import (
    PromptMode,
    RateLimitError,
    build_prompt,
    estimate_cost,
    extract_json_object,
    parse_llm_payload_to_forecast,
)
from regimebench.schemas import MarketPacket, RegimeForecast, TelemetryRecord

_RATE_LIMIT_MARKERS: tuple[str, ...] = (
    "5-hour limit",
    "usage limit",
    "rate limit",
    "quota exceeded",
    "credit balance is too low",
    "overloaded_error",
)


def _check_rate_limit(text: str) -> None:
    low = text.lower()
    for marker in _RATE_LIMIT_MARKERS:
        if marker in low:
            raise RateLimitError(f"CLI reported rate/quota limit ({marker!r}): {text[:300]}")


def _safe_cli_env() -> dict[str, str]:
    keep = (
        "PATH",
        "HOME",
        "USER",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
    )
    return {k: os.environ[k] for k in keep if k in os.environ}


class ClaudeCLIAdapter:
    """Invoke local authenticated `claude` Code CLI cleanly without workspace/MCP overhead."""

    def __init__(
        self,
        *,
        model_id: str = "sonnet",
        prompt_mode: PromptMode = "fair",
        effort: str = "low",
        timeout_seconds: float = 180.0,
    ) -> None:
        self.provider: str = "claude-cli"
        self.model_id: str = model_id
        self.prompt_mode: PromptMode = prompt_mode
        self.effort: str = effort
        self.timeout_seconds = timeout_seconds
        self.adapter_name: str = f"claude-cli:{model_id}:{prompt_mode}"

    def _invoke(self, system: str, user: str) -> tuple[str, str, TelemetryRecord]:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="rb_claude_") as tmp:
            tmp_path = Path(tmp)
            mcp_path = tmp_path / "empty_mcp.json"
            mcp_path.write_text('{"mcpServers":{}}', encoding="utf-8")

            cmd = [
                "claude",
                "-p",
                "--model",
                self.model_id,
                "--effort",
                self.effort,
                "--strict-mcp-config",
                "--mcp-config",
                str(mcp_path),
                "--system-prompt",
                system,
                "--output-format",
                "json",
                "--no-session-persistence",
                "--tools",
                "",
            ]
            proc = subprocess.run(
                cmd,
                input=user,
                cwd=tmp,
                env=_safe_cli_env(),
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
                check=False,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        combined = f"{proc.stdout}\n{proc.stderr}"
        _check_rate_limit(combined)
        if proc.returncode != 0:
            raise RuntimeError(
                f"claude CLI failed (exit={proc.returncode}): {(proc.stderr or proc.stdout)[:400]}"
            )

        raw_envelope = json.loads(proc.stdout)
        if isinstance(raw_envelope, list):
            dict_items = [e for e in raw_envelope if isinstance(e, dict)]
            envelope: dict[str, Any] = dict_items[-1] if dict_items else {}
        elif isinstance(raw_envelope, dict):
            envelope = raw_envelope
        else:
            raise RuntimeError(f"unexpected claude CLI JSON type: {type(raw_envelope).__name__}")
        if envelope.get("is_error"):
            err_msg = str(envelope.get("result") or proc.stdout)
            _check_rate_limit(err_msg)
            raise RuntimeError(f"claude CLI error payload: {err_msg[:400]}")

        result_text = str(envelope.get("result", ""))
        usage = envelope.get("usage") or {}
        in_tok = (
            int(usage.get("input_tokens", 0))
            + int(usage.get("cache_creation_input_tokens", 0))
            + int(usage.get("cache_read_input_tokens", 0))
        )
        out_tok = int(usage.get("output_tokens", 0))
        cost_usd = float(envelope.get("total_cost_usd") or 0.0)
        duration_ms = float(envelope.get("duration_ms") or elapsed_ms)

        model_usage = envelope.get("modelUsage") or {}
        canonical_model = self.model_id
        for k in model_usage:
            if "sonnet" in k.lower() or "opus" in k.lower() or "haiku" in k.lower():
                canonical_model = str(k)
                break

        tel = TelemetryRecord(
            prompt_tokens=max(0, in_tok),
            completion_tokens=max(0, out_tok),
            latency_ms=round(max(0.0, duration_ms), 2),
            cost_usd=round(max(0.0, cost_usd), 6),
        )
        return result_text, canonical_model, tel

    def predict(self, packet: MarketPacket) -> RegimeForecast:
        """Predict one `MarketPacket` cleanly."""
        system, user = build_prompt(packet, mode=self.prompt_mode)
        raw_text, canonical_model, tel = self._invoke(system, user)
        parsed = extract_json_object(raw_text)
        return parse_llm_payload_to_forecast(
            parsed,
            packet,
            system_version=f"claude-cli-{canonical_model}-{self.prompt_mode}",
            telemetry=tel,
        )

    def predict_batch(
        self,
        items: Sequence[BatchItem],
    ) -> tuple[dict[str, RegimeForecast], list[BatchItem]]:
        """Predict a spaced batch of `BatchItem`s and return `(parsed_map, missing_items)`."""
        if not items:
            return {}, []
        if len(items) == 1:
            it = items[0]
            return {it.item_id: self.predict(it.packet)}, []

        system, user = build_batch_prompt(items, mode=self.prompt_mode)
        raw_text, canonical_model, tel = self._invoke(system, user)
        return parse_batch_response(
            raw_text,
            items,
            system_version=f"claude-cli-{canonical_model}-{self.prompt_mode}",
            total_telemetry=tel,
        )


class CodexCLIAdapter:
    """Invoke local authenticated `codex exec` cleanly in read-only isolated mode."""

    def __init__(
        self,
        *,
        model_id: str = "gpt-6-luna",
        prompt_mode: PromptMode = "fair",
        effort: str = "low",
        timeout_seconds: float = 240.0,
    ) -> None:
        self.provider: str = "codex-cli"
        self.model_id: str = model_id
        self.prompt_mode: PromptMode = prompt_mode
        self.effort: str = effort
        self.timeout_seconds = timeout_seconds
        self.adapter_name: str = f"codex-cli:{model_id}:{prompt_mode}"

    def _invoke(self, system: str, user: str) -> tuple[str, TelemetryRecord]:
        t0 = time.perf_counter()
        full_prompt = f"{system}\n\n{user}"
        with tempfile.TemporaryDirectory(prefix="rb_codex_") as tmp:
            cmd = [
                "codex",
                "exec",
                "--json",
                "--ephemeral",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "-c",
                'approval_policy="never"',
                "-c",
                f'model_reasoning_effort="{self.effort}"',
            ]
            if self.model_id and self.model_id != "default":
                cmd.extend(["-m", self.model_id])
            cmd.append("-")

            proc = subprocess.run(
                cmd,
                input=full_prompt,
                cwd=tmp,
                env=_safe_cli_env(),
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
                check=False,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        combined = f"{proc.stdout}\n{proc.stderr}"
        _check_rate_limit(combined)
        if proc.returncode != 0:
            raise RuntimeError(
                f"codex exec failed (exit={proc.returncode}): {(proc.stderr or proc.stdout)[:400]}"
            )

        agent_text = ""
        in_tok = 0
        out_tok = 0
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            if not stripped.startswith("{"):
                continue
            try:
                ev: dict[str, Any] = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            ev_type = ev.get("type")
            if ev_type == "item.completed":
                item = ev.get("item") or {}
                if item.get("type") == "agent_message" and "text" in item:
                    agent_text = str(item["text"])
            elif ev_type == "turn.completed":
                usage = ev.get("usage") or {}
                in_tok = int(usage.get("input_tokens", 0))
                out_tok = int(usage.get("output_tokens", 0))

        if not agent_text:
            raise RuntimeError(f"codex exec produced no agent_message text: {combined[:300]}")

        tel = TelemetryRecord(
            prompt_tokens=max(0, in_tok),
            completion_tokens=max(0, out_tok),
            latency_ms=round(elapsed_ms, 2),
            cost_usd=round(estimate_cost(self.model_id, in_tok, out_tok), 6),
        )
        return agent_text, tel

    def predict(self, packet: MarketPacket) -> RegimeForecast:
        """Predict one `MarketPacket` cleanly."""
        system, user = build_prompt(packet, mode=self.prompt_mode)
        raw_text, tel = self._invoke(system, user)
        parsed = extract_json_object(raw_text)
        return parse_llm_payload_to_forecast(
            parsed,
            packet,
            system_version=f"codex-cli-{self.model_id}-{self.prompt_mode}",
            telemetry=tel,
        )

    def predict_batch(
        self,
        items: Sequence[BatchItem],
    ) -> tuple[dict[str, RegimeForecast], list[BatchItem]]:
        """Predict a spaced batch of `BatchItem`s and return `(parsed_map, missing_items)`."""
        if not items:
            return {}, []
        if len(items) == 1:
            it = items[0]
            return {it.item_id: self.predict(it.packet)}, []

        system, user = build_batch_prompt(items, mode=self.prompt_mode)
        raw_text, tel = self._invoke(system, user)
        return parse_batch_response(
            raw_text,
            items,
            system_version=f"codex-cli-{self.model_id}-{self.prompt_mode}",
            total_telemetry=tel,
        )
