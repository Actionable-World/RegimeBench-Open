"""Strict Pydantic v2 contracts, method-type taxonomy, and Gate A auditing."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from regimebench.taxonomy import (
    ALL_HORIZONS,
    HORIZON_PROFILES,
    HORIZON_TO_MINUTES,
    INTRADAY_HORIZONS,
    REGIME_STATES,
    TAXONOMY_VERSION,
    Horizon,
    HorizonProfile,
    RegimeState,
)

__all__ = [
    "ALL_HORIZONS",
    "ALL_TRACK_IDS",
    "CATEGORY_LABELS",
    "CITATION_RE",
    "HORIZON_PROFILES",
    "HORIZON_TO_MINUTES",
    "INTRADAY_HORIZONS",
    "METHOD_TYPES",
    "METHOD_TYPE_CATEGORY",
    "METHOD_TYPE_LABELS",
    "SHA256_RE",
    "SIGNAL_ID_RE",
    "TRACK_IDS",
    "TRACK_LABELS",
    "VERIFICATION_LABELS",
    "CatalystTag",
    "EvalMode",
    "GateAResult",
    "Horizon",
    "HorizonProfile",
    "LeaderboardCategory",
    "MarketPacket",
    "MethodType",
    "RegimeForecast",
    "ScalarValue",
    "SemanticFactorVector",
    "SignalItem",
    "StrictModel",
    "SubmissionMetadata",
    "TelemetryRecord",
    "TrackId",
    "VerificationStatus",
    "audit_gate_a",
    "canonical_sha256",
    "extract_citation_ids",
    "require_tz_utc",
    "validate_finite_scalars",
]

TrackId = Literal["crypto-24x7", "tokenized-stocks", "commodities-fx"]
TRACK_IDS: tuple[TrackId, ...] = ("crypto-24x7", "tokenized-stocks")
ALL_TRACK_IDS: tuple[TrackId, ...] = ("crypto-24x7", "tokenized-stocks", "commodities-fx")
TRACK_LABELS: dict[TrackId, str] = {
    "crypto-24x7": "Crypto 24/7",
    "tokenized-stocks": "Tokenized Stocks 24/7",
    "commodities-fx": "Commodities & FX 24/7",
}

EvalMode = Literal["replay", "live"]
LeaderboardCategory = Literal["models_ml", "agent_harness"]
CATEGORY_LABELS: dict[LeaderboardCategory, str] = {
    "models_ml": "Models & ML",
    "agent_harness": "Agent / Harness",
}

MethodType = Literal[
    "non_llm_baseline",
    "non_llm_algorithm",
    "zero_shot_model",
    "fair_prompt_model",
    "fine_tuned_model",
    "open_harness",
    "closed_harness",
]
METHOD_TYPES: tuple[MethodType, ...] = (
    "non_llm_baseline",
    "non_llm_algorithm",
    "zero_shot_model",
    "fair_prompt_model",
    "fine_tuned_model",
    "open_harness",
    "closed_harness",
)
METHOD_TYPE_LABELS: dict[MethodType, str] = {
    "non_llm_baseline": "Non-LLM Baseline",
    "non_llm_algorithm": "Non-LLM Algorithm",
    "zero_shot_model": "Zero-Shot Model",
    "fair_prompt_model": "Fair-Prompt LLM",
    "fine_tuned_model": "Fine-Tuned / Distilled Model",
    "open_harness": "Open Agent Harness",
    "closed_harness": "Proprietary Harness",
}
METHOD_TYPE_CATEGORY: dict[MethodType, LeaderboardCategory] = {
    "non_llm_baseline": "models_ml",
    "non_llm_algorithm": "models_ml",
    "zero_shot_model": "models_ml",
    "fair_prompt_model": "models_ml",
    "fine_tuned_model": "models_ml",
    "open_harness": "agent_harness",
    "closed_harness": "agent_harness",
}

VerificationStatus = Literal["reproducible_open", "commit_verified", "self_reported"]
VERIFICATION_LABELS: dict[VerificationStatus, str] = {
    "reproducible_open": "Reproducible Open",
    "commit_verified": "Commit Verified",
    "self_reported": "Self-Reported",
}

CatalystTag = Literal[
    "none",
    "macro_print",
    "central_bank",
    "earnings_guidance",
    "etf_flow_shift",
    "positioning_squeeze",
    "geopolitical_regulatory",
    "session_structure",
]
ScalarValue = float | int | bool | str | None

SIGNAL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{1,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CITATION_RE = re.compile(r"\[sig:([a-z0-9][a-z0-9_.:-]{1,63})\]")


class StrictModel(BaseModel):
    """Immutable strict Pydantic v2 base model forbidding undeclared fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def require_tz_utc(dt: datetime, field_name: str) -> datetime:
    """Normalize any timezone-aware datetime to UTC; reject naive datetimes."""
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return dt.astimezone(UTC)


def validate_finite_scalars(mapping: Mapping[str, ScalarValue], *, context: str) -> None:
    """Verify scalar mapping keys match signal ID rules and floats are finite."""
    for key, val in mapping.items():
        if not SIGNAL_ID_RE.match(key):
            raise ValueError(f"{context} key {key!r} must match {SIGNAL_ID_RE.pattern}")
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError(f"{context}[{key!r}] contains non-finite float {val!r}")


def _canonical_json_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return require_tz_utc(value, "datetime").isoformat(timespec="microseconds")
    if isinstance(value, Mapping):
        return {str(k): _canonical_json_value(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(item) for item in value]
    return value


def canonical_sha256(payload: Any) -> str:
    """Compute a deterministic lowercase SHA-256 hex digest over canonical JSON."""
    encoded = json.dumps(
        _canonical_json_value(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class SignalItem(StrictModel):
    """One timestamped exogenous or calendar signal item inside a point-in-time packet."""

    signal_id: str
    source: str = Field(min_length=1)
    published_utc: datetime
    ingested_utc: datetime
    summary: str = Field(min_length=1)
    payload: dict[str, ScalarValue] = Field(default_factory=dict)
    sha256: str

    @field_validator("signal_id")
    @classmethod
    def _check_signal_id(cls, value: str) -> str:
        if not SIGNAL_ID_RE.match(value):
            raise ValueError(f"signal_id {value!r} must match {SIGNAL_ID_RE.pattern}")
        return value

    @field_validator("source", "summary")
    @classmethod
    def _check_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text field cannot be blank")
        return stripped

    @field_validator("published_utc", "ingested_utc")
    @classmethod
    def _check_tz(cls, value: datetime) -> datetime:
        return require_tz_utc(value, "timestamp")

    @field_validator("payload")
    @classmethod
    def _check_payload(cls, value: dict[str, ScalarValue]) -> dict[str, ScalarValue]:
        validate_finite_scalars(value, context="SignalItem.payload")
        return value

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, value: str) -> str:
        if not SHA256_RE.match(value):
            raise ValueError("sha256 must be a 64-character lowercase hex digest")
        return value

    @classmethod
    def build(
        cls,
        *,
        signal_id: str,
        source: str,
        published_utc: datetime,
        ingested_utc: datetime,
        summary: str,
        payload: Mapping[str, ScalarValue] | None = None,
    ) -> SignalItem:
        """Construct a `SignalItem` with its deterministic canonical SHA-256 digest."""
        payload_dict = dict(payload or {})
        validate_finite_scalars(payload_dict, context="SignalItem.payload")
        pub = require_tz_utc(published_utc, "published_utc")
        ing = require_tz_utc(ingested_utc, "ingested_utc")
        digest = canonical_sha256(
            {
                "signal_id": signal_id,
                "source": source.strip(),
                "published_utc": pub,
                "ingested_utc": ing,
                "summary": summary.strip(),
                "payload": payload_dict,
            }
        )
        return cls(
            signal_id=signal_id,
            source=source,
            published_utc=pub,
            ingested_utc=ing,
            summary=summary,
            payload=payload_dict,
            sha256=digest,
        )


class MarketPacket(StrictModel):
    """Frozen, SHA-256-addressed point-in-time market and exogenous context packet."""

    schema_version: Literal[1] = 1
    packet_id: str
    track_id: TrackId
    horizon: Horizon
    as_of_utc: datetime
    universe: tuple[str, ...] = Field(min_length=1)
    market_microstructure: dict[str, ScalarValue] = Field(default_factory=dict)
    structured_exogenous: dict[str, ScalarValue] = Field(default_factory=dict)
    semantic_events: tuple[SignalItem, ...] = ()
    missing_sources: tuple[str, ...] = ()
    is_deidentified: bool = False

    @field_validator("packet_id")
    @classmethod
    def _check_packet_id(cls, value: str) -> str:
        if not SHA256_RE.match(value):
            raise ValueError("packet_id must be a 64-character lowercase hex digest")
        return value

    @field_validator("as_of_utc")
    @classmethod
    def _check_as_of(cls, value: datetime) -> datetime:
        return require_tz_utc(value, "as_of_utc")

    @field_validator("universe")
    @classmethod
    def _check_universe(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(s.strip() for s in value)
        if any(not s for s in cleaned):
            raise ValueError("universe entries cannot be blank")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("universe entries must be unique")
        return cleaned

    @field_validator("missing_sources")
    @classmethod
    def _check_missing_sources(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(s.strip() for s in value)
        if any(not s for s in cleaned):
            raise ValueError("missing_sources entries cannot be blank")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("missing_sources entries must be unique")
        return cleaned

    @field_validator("market_microstructure")
    @classmethod
    def _check_micro(cls, value: dict[str, ScalarValue]) -> dict[str, ScalarValue]:
        validate_finite_scalars(value, context="market_microstructure")
        return value

    @field_validator("structured_exogenous")
    @classmethod
    def _check_exo(cls, value: dict[str, ScalarValue]) -> dict[str, ScalarValue]:
        validate_finite_scalars(value, context="structured_exogenous")
        return value

    @model_validator(mode="after")
    def _validate_causality_and_namespaces(self) -> MarketPacket:
        for item in self.semantic_events:
            if item.published_utc > self.as_of_utc:
                raise ValueError(
                    f"future leakage in semantic event {item.signal_id!r}: "
                    f"published_utc {item.published_utc.isoformat()} > "
                    f"as_of_utc {self.as_of_utc.isoformat()}"
                )
            if item.ingested_utc > self.as_of_utc:
                raise ValueError(
                    f"future leakage in semantic event {item.signal_id!r}: "
                    f"ingested_utc {item.ingested_utc.isoformat()} > "
                    f"as_of_utc {self.as_of_utc.isoformat()}"
                )

        micro_keys = set(self.market_microstructure.keys())
        exo_keys = set(self.structured_exogenous.keys())
        event_ids = [item.signal_id for item in self.semantic_events]
        if len(set(event_ids)) != len(event_ids):
            raise ValueError("duplicate signal_id entries in semantic_events")
        event_set = set(event_ids)

        overlap = sorted(
            (micro_keys & exo_keys) | (micro_keys & event_set) | (exo_keys & event_set)
        )
        if overlap:
            raise ValueError(
                f"signal namespace collision across micro/exogenous/semantic: {', '.join(overlap)}"
            )
        return self

    @classmethod
    def build(
        cls,
        *,
        track_id: TrackId,
        as_of_utc: datetime,
        horizon: Horizon,
        universe: Sequence[str],
        market_microstructure: Mapping[str, ScalarValue] | None = None,
        structured_exogenous: Mapping[str, ScalarValue] | None = None,
        semantic_events: Sequence[SignalItem] = (),
        missing_sources: Sequence[str] = (),
        is_deidentified: bool = False,
    ) -> MarketPacket:
        """Build a packet and compute its canonical SHA-256 `packet_id`."""
        as_of = require_tz_utc(as_of_utc, "as_of_utc")
        univ_tuple = tuple(s.strip() for s in universe)
        micro_dict = dict(market_microstructure or {})
        exo_dict = dict(structured_exogenous or {})
        validate_finite_scalars(micro_dict, context="market_microstructure")
        validate_finite_scalars(exo_dict, context="structured_exogenous")
        events_tuple = tuple(semantic_events)
        missing_tuple = tuple(s.strip() for s in missing_sources)

        packet_id = canonical_sha256(
            {
                "schema_version": 1,
                "track_id": track_id,
                "as_of_utc": as_of,
                "horizon": horizon,
                "universe": list(univ_tuple),
                "market_microstructure": micro_dict,
                "structured_exogenous": exo_dict,
                "semantic_events": [item.sha256 for item in events_tuple],
                "missing_sources": list(missing_tuple),
                "is_deidentified": is_deidentified,
            }
        )
        return cls(
            packet_id=packet_id,
            track_id=track_id,
            as_of_utc=as_of,
            horizon=horizon,
            universe=univ_tuple,
            market_microstructure=micro_dict,
            structured_exogenous=exo_dict,
            semantic_events=events_tuple,
            missing_sources=missing_tuple,
            is_deidentified=is_deidentified,
        )

    def valid_signal_ids(self) -> frozenset[str]:
        """Return every valid `signal_id` citable via `[sig:<id>]` from this packet."""
        return frozenset(
            set(self.market_microstructure.keys())
            | set(self.structured_exogenous.keys())
            | {item.signal_id for item in self.semantic_events}
        )


class SemanticFactorVector(StrictModel):
    """Typed, bounded semantic risk factors emitted alongside regime probabilities."""

    macro_surprise_shock: float = Field(ge=-1.0, le=1.0)
    liquidity_stress: float = Field(ge=0.0, le=1.0)
    catalyst_repricing_risk: float = Field(ge=0.0, le=1.0)
    cross_asset_contagion: float = Field(ge=0.0, le=1.0)
    narrative_crowding: float = Field(ge=-1.0, le=1.0)
    catalyst_tag: CatalystTag

    @model_validator(mode="after")
    def _check_finite(self) -> SemanticFactorVector:
        for name in (
            "macro_surprise_shock",
            "liquidity_stress",
            "catalyst_repricing_risk",
            "cross_asset_contagion",
            "narrative_crowding",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        return self


class TelemetryRecord(StrictModel):
    """Per-forecast runtime cost and latency telemetry for Pareto analysis."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _check_finite(self) -> TelemetryRecord:
        if not math.isfinite(self.latency_ms) or not math.isfinite(self.cost_usd):
            raise ValueError("latency_ms and cost_usd must be finite")
        return self


class RegimeForecast(StrictModel):
    """Canonical `RegimeBench-Open` forecast payload across 5 states + continuous heads."""

    schema_version: Literal[1] = 1
    taxonomy_version: Literal["regime-tax-v2"] = TAXONOMY_VERSION
    packet_id: str
    track_id: TrackId
    as_of_utc: datetime
    emitted_at_utc: datetime
    system_version: str = Field(min_length=1)
    horizon: Horizon
    regime_state: RegimeState
    state_probabilities: dict[RegimeState, float]
    transition_hazard: float = Field(ge=0.0, le=1.0)
    directional_tilt: float = Field(ge=-1.0, le=1.0)
    epistemic_uncertainty: float = Field(ge=0.0, le=1.0)
    semantic_factors: SemanticFactorVector
    causal_rationale: tuple[str, ...] = Field(min_length=1, max_length=5)
    skeptic_rebuttal: str | None = None
    telemetry: TelemetryRecord = Field(default_factory=TelemetryRecord)

    @field_validator("packet_id")
    @classmethod
    def _check_packet_id(cls, value: str) -> str:
        if not SHA256_RE.match(value):
            raise ValueError("packet_id must be a 64-character lowercase hex digest")
        return value

    @field_validator("as_of_utc", "emitted_at_utc")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return require_tz_utc(value, "timestamp")

    @field_validator("system_version")
    @classmethod
    def _check_system_version(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("system_version cannot be blank")
        return stripped

    @field_validator("causal_rationale")
    @classmethod
    def _check_rationale(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(line.strip() for line in value)
        if any(not line for line in cleaned):
            raise ValueError("causal_rationale bullets cannot be blank")
        return cleaned

    @field_validator("skeptic_rebuttal")
    @classmethod
    def _check_skeptic(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("skeptic_rebuttal cannot be blank if provided")
        return stripped

    @model_validator(mode="after")
    def _check_simplex_and_scalars(self) -> RegimeForecast:
        for name in ("transition_hazard", "directional_tilt", "epistemic_uncertainty"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")

        if set(self.state_probabilities.keys()) != set(REGIME_STATES):
            raise ValueError(f"state_probabilities must define exactly {REGIME_STATES}")
        total = 0.0
        for state in REGIME_STATES:
            prob = self.state_probabilities[state]
            if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
                raise ValueError(f"invalid probability for {state}: {prob!r}")
            total += prob
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"state_probabilities sum {total:.6f} deviates from 1.0 by > 1e-4")

        max_prob = max(self.state_probabilities.values())
        if self.state_probabilities[self.regime_state] < max_prob - 1e-9:
            raise ValueError(
                f"regime_state {self.regime_state!r} does not match maximum probability"
            )
        return self


class SubmissionMetadata(StrictModel):
    """Identity, category, explicit method-type classification, and provenance of an entry."""

    schema_version: Literal[1] = 1
    submission_id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]+$")
    name: str = Field(min_length=2, max_length=80)
    category: LeaderboardCategory
    method_type: MethodType
    method_label: str = Field(min_length=3, max_length=48)
    verification_status: VerificationStatus = "reproducible_open"
    mode: EvalMode = "replay"
    dataset_version: str = Field(min_length=1)
    dataset_sha256: str
    provider: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    open_weights: bool = False
    open_harness: bool = True
    authors: tuple[str, ...] = Field(min_length=1)
    repo_or_url: str = Field(default="https://github.com/Actionable-World/RegimeBench-Open")
    notes: str = ""
    created_utc: datetime

    @field_validator("dataset_sha256")
    @classmethod
    def _check_ds_sha(cls, value: str) -> str:
        if not SHA256_RE.match(value):
            raise ValueError("dataset_sha256 must be a 64-character lowercase hex digest")
        return value

    @field_validator("created_utc")
    @classmethod
    def _check_created(cls, value: datetime) -> datetime:
        return require_tz_utc(value, "created_utc")

    @model_validator(mode="after")
    def _check_method_alignment(self) -> SubmissionMetadata:
        expected_cat = METHOD_TYPE_CATEGORY[self.method_type]
        if self.category != expected_cat:
            raise ValueError(
                f"category {self.category!r} conflicts with method_type {self.method_type!r} "
                f"(expected {expected_cat!r})"
            )
        expected_label = METHOD_TYPE_LABELS[self.method_type]
        if self.method_label != expected_label:
            raise ValueError(
                f"method_label {self.method_label!r} must equal {expected_label!r} "
                f"for method_type {self.method_type!r}"
            )
        return self


class GateAResult(StrictModel):
    """Outcome of programmatic Gate A process-integrity auditing."""

    passed: bool
    reasons: tuple[str, ...]
    cited_signal_ids: tuple[str, ...]
    unknown_signal_ids: tuple[str, ...]


def extract_citation_ids(text: str) -> tuple[str, ...]:
    """Extract ordered unique `[sig:<id>]` citations from rationale text."""
    seen: dict[str, None] = {}
    for match in CITATION_RE.finditer(text):
        seen.setdefault(match.group(1), None)
    return tuple(seen.keys())


def audit_gate_a(
    packet: MarketPacket,
    forecast: RegimeForecast,
    *,
    max_latency_seconds: float | None = 300.0,
    require_skeptic: bool = True,
) -> GateAResult:
    """Verify Gate A process integrity (identity, citations, Skeptic rebuttal, latency)."""
    if max_latency_seconds is not None and (
        not math.isfinite(max_latency_seconds) or max_latency_seconds < 0.0
    ):
        raise ValueError("max_latency_seconds must be finite and >= 0")

    reasons: list[str] = []
    if forecast.packet_id != packet.packet_id:
        reasons.append("packet_id_mismatch")
    if forecast.track_id != packet.track_id:
        reasons.append("track_id_mismatch")
    if forecast.as_of_utc != packet.as_of_utc:
        reasons.append("as_of_utc_mismatch")
    if forecast.horizon != packet.horizon:
        reasons.append("horizon_mismatch")

    if not packet.is_deidentified:
        latency_s = (forecast.emitted_at_utc - forecast.as_of_utc).total_seconds()
        if latency_s < 0.0:
            reasons.append("emitted_before_as_of")
        elif max_latency_seconds is not None and latency_s > max_latency_seconds:
            reasons.append("latency_exceeded")

    valid_ids = packet.valid_signal_ids()
    cited_order: dict[str, None] = {}
    unknown_order: dict[str, None] = {}
    missing_citation_bullet = False

    for bullet in forecast.causal_rationale:
        bullet_ids = extract_citation_ids(bullet)
        if not bullet_ids:
            missing_citation_bullet = True
        for sig_id in bullet_ids:
            cited_order.setdefault(sig_id, None)
            if sig_id not in valid_ids:
                unknown_order.setdefault(sig_id, None)

    if missing_citation_bullet:
        reasons.append("missing_signal_citation")
    if unknown_order:
        reasons.append("unknown_signal_citation")

    if require_skeptic:
        if forecast.skeptic_rebuttal is None:
            reasons.append("missing_skeptic_rebuttal")
        else:
            compact_len = len("".join(forecast.skeptic_rebuttal.split()))
            if compact_len < 20:
                reasons.append("trivial_skeptic_rebuttal")
            elif forecast.skeptic_rebuttal.strip() in set(forecast.causal_rationale):
                reasons.append("duplicate_skeptic_rebuttal")

    return GateAResult(
        passed=(len(reasons) == 0),
        reasons=tuple(reasons),
        cited_signal_ids=tuple(cited_order.keys()),
        unknown_signal_ids=tuple(unknown_order.keys()),
    )
