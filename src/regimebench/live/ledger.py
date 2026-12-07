"""Cryptographic SHA-256 commit-before-close ledger contracts for `RegimeBench-Live`."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal

from pydantic import field_validator

from regimebench.schemas import (
    SHA256_RE,
    Horizon,
    MarketPacket,
    RegimeForecast,
    StrictModel,
    TrackId,
    canonical_sha256,
    require_tz_utc,
)
from regimebench.taxonomy import RegimeState


class LivePacketRecord(StrictModel):
    """Unresolved live market packet + pre-frozen causal quantile thresholds."""

    schema_version: Literal[1] = 1
    packet_id: str
    track_id: TrackId
    horizon: Horizon
    as_of_utc: datetime
    settles_after_utc: datetime
    session_bucket: str
    packet: MarketPacket
    thresholds_snapshot: dict[str, float]
    past_4h_return: float
    packet_sha256: str

    @field_validator("packet_id", "packet_sha256")
    @classmethod
    def _check_sha(cls, value: str) -> str:
        if not SHA256_RE.match(value):
            raise ValueError("digest must be 64-char hex sha256")
        return value

    @field_validator("as_of_utc", "settles_after_utc")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return require_tz_utc(value, "timestamp")


class LiveCommitment(StrictModel):
    """Pre-close cryptographic commitment (plus optional revealed forecast payload)."""

    schema_version: Literal[1] = 1
    commit_id: str
    submission_id: str
    packet_id: str
    track_id: TrackId
    horizon: Horizon
    as_of_utc: datetime
    committed_at_utc: datetime
    forecast_sha256: str
    revealed_forecast: RegimeForecast | None = None

    @field_validator("packet_id", "forecast_sha256")
    @classmethod
    def _check_sha(cls, value: str) -> str:
        if not SHA256_RE.match(value):
            raise ValueError("digest must be 64-char hex sha256")
        return value

    @field_validator("as_of_utc", "committed_at_utc")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return require_tz_utc(value, "timestamp")

    def verify_commit_timing(self, *, grace_minutes: int = 15) -> bool:
        """Return True iff commitment arrived on or before `as_of_utc + grace_minutes`."""
        return self.committed_at_utc <= self.as_of_utc + timedelta(minutes=grace_minutes)

    def verify_reveal(self) -> bool:
        """Return True iff `revealed_forecast` matches `forecast_sha256` and `packet_id`."""
        if self.revealed_forecast is None:
            return False
        if self.revealed_forecast.packet_id != self.packet_id:
            return False
        return compute_forecast_digest(self.revealed_forecast) == self.forecast_sha256


class LiveSettlementRecord(StrictModel):
    """Deterministic post-horizon outcome settlement for one live packet."""

    schema_version: Literal[1] = 1
    packet_id: str
    track_id: TrackId
    horizon: Horizon
    as_of_utc: datetime
    settled_at_utc: datetime
    ground_truth_state: RegimeState
    transition_realized: bool | None
    tail_shock_realized: bool
    forward_basket_return: float
    reason: str
    settlement_sha256: str

    @field_validator("packet_id", "settlement_sha256")
    @classmethod
    def _check_sha(cls, value: str) -> str:
        if not SHA256_RE.match(value):
            raise ValueError("digest must be 64-char hex sha256")
        return value

    @field_validator("as_of_utc", "settled_at_utc")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return require_tz_utc(value, "timestamp")


def compute_forecast_digest(forecast: RegimeForecast) -> str:
    """Compute canonical SHA-256 digest of a `RegimeForecast` for commit-reveal verification."""
    return canonical_sha256(forecast.model_dump(mode="json"))
