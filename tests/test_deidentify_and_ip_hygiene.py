"""Zero-leakage de-identification tests and automated IP-hygiene scanner."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from regimebench.deidentify import SYNTHETIC_EPOCH, audit_no_leakage, deidentify_packet
from regimebench.schemas import MarketPacket, SignalItem

REPO_ROOT = Path(__file__).resolve().parents[1]

# Ensure zero proprietary or internal workspace identifiers leak into the public repo.
FORBIDDEN_INTERNAL_TOKENS: tuple[str, ...] = (
    "rsi-trading",
    "rsi-referee",
    "rt_regime_bench",
    "rt_regime_harness",
    "rt_referee",
    "brain1_microstructure",
    "b1_hazard",
    "r3_hazard",
    "incumbent_probs",
)


def test_deidentify_strips_dates_tickers_venues_and_raw_prices() -> None:
    as_of = datetime(2026, 8, 12, 12, 0, tzinfo=UTC)
    ev = SignalItem.build(
        signal_id="fomc_alert_2026",
        source="Hyperliquid / FOMC Calendar",
        published_utc=as_of - timedelta(minutes=15),
        ingested_utc=as_of - timedelta(minutes=14),
        summary="NVDA on Hyperliquid reacts ahead of August 12, 2026 CPI print ($135.50).",
        payload={"nvda_mark": 135.50, "nvda_ret_bps": 42.0},
    )
    pkt = MarketPacket.build(
        track_id="tokenized-stocks",
        as_of_utc=as_of,
        horizon="4h",
        universe=("xyz:NVDA", "xyz:TSLA"),
        market_microstructure={"rv_z": 1.4, "nvda_close": 135.50},
        structured_exogenous={"session_bucket": "us_premarket_830", "btc_ret_bps": 12.0},
        semantic_events=(ev,),
        is_deidentified=False,
    )
    assert not audit_no_leakage(pkt).clean

    bundle = deidentify_packet(pkt)
    assert bundle.packet.is_deidentified
    assert bundle.packet.as_of_utc == SYNTHETIC_EPOCH
    assert "nvda_close" in bundle.dropped_raw_keys
    assert "nvda_close" not in bundle.packet.market_microstructure
    assert audit_no_leakage(bundle.packet).clean
    dumped = bundle.packet.model_dump_json()
    assert "2026" not in dumped
    assert "NVDA" not in dumped
    assert "Hyperliquid" not in dumped
    assert "$135" not in dumped


def test_packet_rejects_future_semantic_event() -> None:
    as_of = datetime(2026, 8, 12, 12, 0, tzinfo=UTC)
    future_ev = SignalItem.build(
        signal_id="future_item",
        source="calendar",
        published_utc=as_of + timedelta(minutes=1),
        ingested_utc=as_of + timedelta(minutes=2),
        summary="Future leak",
    )
    with pytest.raises(ValueError, match="future leakage"):
        MarketPacket.build(
            track_id="crypto-24x7",
            as_of_utc=as_of,
            horizon="4h",
            universe=("BTC",),
            semantic_events=(future_ev,),
        )


def test_repo_contains_no_proprietary_internal_identifiers() -> None:
    scan_roots = [
        REPO_ROOT / "src",
        REPO_ROOT / "tests",
        REPO_ROOT / "scripts",
        REPO_ROOT / "README.md",
    ]
    for folder_name in ("docs", "site", "submissions"):
        p = REPO_ROOT / folder_name
        if p.exists():
            scan_roots.append(p)

    offenders: list[str] = []
    this_file = Path(__file__).resolve()
    for root in scan_roots:
        files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
        for fpath in files:
            if fpath.resolve() == this_file:
                continue
            if fpath.suffix.lower() not in {
                ".py",
                ".md",
                ".html",
                ".css",
                ".js",
                ".sh",
                ".yml",
                ".yaml",
                ".json",
                ".toml",
            }:
                continue
            if fpath.name == "predictions.jsonl" or fpath.name == "cf_predictions.jsonl":
                continue
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            for tok in FORBIDDEN_INTERNAL_TOKENS:
                if tok in text:
                    offenders.append(f"{fpath.relative_to(REPO_ROOT)}:{tok}")

    assert not offenders, f"Proprietary/internal tokens found: {offenders}"
