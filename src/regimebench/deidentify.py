"""Zero-leakage de-identification engine and leakage auditor for `RegimeBench-Open`."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from regimebench.schemas import MarketPacket, ScalarValue, SignalItem

SYNTHETIC_EPOCH = datetime(2000, 1, 1, 0, 0, tzinfo=UTC)

_RAW_PRICE_KEY_TOKENS: frozenset[str] = frozenset(
    {
        "price",
        "close",
        "open",
        "high",
        "low",
        "mark",
        "oracle",
        "spot",
        "nav",
        "equity_usd",
        "bid",
        "ask",
        "vwap",
    }
)
_RELATIVE_SUFFIXES: tuple[str, ...] = (
    "_z",
    "_pct",
    "_bps",
    "_ratio",
    "_ret",
    "_atr",
    "_norm",
    "_diff",
    "_chg",
    "_slope",
)

_ENTITY_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?<![a-z0-9])(?:federal\s+reserve|fomc|fed|powell)(?![a-z0-9])", re.IGNORECASE
        ),
        "CENTRAL_BANK_ALPHA",
    ),
    (re.compile(r"(?<![a-z0-9])(?:ecb|lagarde)(?![a-z0-9])", re.IGNORECASE), "CENTRAL_BANK_BETA"),
    (re.compile(r"(?<![a-z0-9])(?:boj|ueda)(?![a-z0-9])", re.IGNORECASE), "CENTRAL_BANK_GAMMA"),
    (
        re.compile(r"(?<![a-z0-9])(?:core\s+cpi|cpi|core\s+pce|pce)(?![a-z0-9])", re.IGNORECASE),
        "INFLATION_PRINT",
    ),
    (
        re.compile(r"(?<![a-z0-9])(?:nonfarm\s+payrolls|nfp)(?![a-z0-9])", re.IGNORECASE),
        "LABOR_PRINT",
    ),
    (re.compile(r"(?<![a-z0-9])gdp(?![a-z0-9])", re.IGNORECASE), "GROWTH_PRINT"),
    (
        re.compile(
            r"(?<![a-z0-9])(?:hyperliquid|binance|deribit|coinbase|nasdaq|nyse|cme|hip-?3)(?![a-z0-9])",
            re.IGNORECASE,
        ),
        "VENUE_REF",
    ),
    (re.compile(r"(?<![a-z0-9])(?:sec|cftc)(?![a-z0-9])", re.IGNORECASE), "REGULATOR_ALPHA"),
)

_KNOWN_SYMBOL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![a-z0-9])xyz:nvda(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_01"),
    (re.compile(r"(?<![a-z0-9])(?:nvda|nvidia)(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_01"),
    (re.compile(r"(?<![a-z0-9])xyz:tsla(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_02"),
    (re.compile(r"(?<![a-z0-9])(?:tsla|tesla)(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_02"),
    (re.compile(r"(?<![a-z0-9])xyz:aapl(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_03"),
    (re.compile(r"(?<![a-z0-9])(?:aapl|apple)(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_03"),
    (re.compile(r"(?<![a-z0-9])xyz:amzn(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_04"),
    (re.compile(r"(?<![a-z0-9])(?:amzn|amazon)(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_04"),
    (re.compile(r"(?<![a-z0-9])xyz:meta(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_05"),
    (re.compile(r"(?<![a-z0-9])xyz:msft(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_06"),
    (re.compile(r"(?<![a-z0-9])(?:msft|microsoft)(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_06"),
    (re.compile(r"(?<![a-z0-9])xyz:(?:sp500|xyz100)(?![a-z0-9])", re.IGNORECASE), "INDEX_REF_01"),
    (
        re.compile(r"(?<![a-z0-9])(?:sp500|s&p\s*500|xyz100)(?![a-z0-9])", re.IGNORECASE),
        "INDEX_REF_01",
    ),
    (
        re.compile(r"(?<![a-z0-9])(?:btcusdt|btc|bitcoin)(?![a-z0-9])", re.IGNORECASE),
        "CRYPTO_REF_01",
    ),
    (
        re.compile(r"(?<![a-z0-9])(?:ethusdt|eth|ethereum)(?![a-z0-9])", re.IGNORECASE),
        "CRYPTO_REF_02",
    ),
    (
        re.compile(r"(?<![a-z0-9])(?:solusdt|sol|solana)(?![a-z0-9])", re.IGNORECASE),
        "CRYPTO_REF_03",
    ),
    (re.compile(r"(?<![a-z0-9])xyz:gold(?![a-z0-9])", re.IGNORECASE), "COMMODITY_REF_01"),
    (re.compile(r"(?<![a-z0-9])gold(?![a-z0-9])", re.IGNORECASE), "COMMODITY_REF_01"),
    (re.compile(r"(?<![a-z0-9])xyz:silver(?![a-z0-9])", re.IGNORECASE), "COMMODITY_REF_02"),
    (re.compile(r"(?<![a-z0-9])silver(?![a-z0-9])", re.IGNORECASE), "COMMODITY_REF_02"),
    (
        re.compile(r"(?<![a-z0-9])(?:xyz:cl|wti|crude(?:\s+oil)?)(?![a-z0-9])", re.IGNORECASE),
        "COMMODITY_REF_03",
    ),
    (re.compile(r"(?<![a-z0-9])(?:xyz:jpy|usdjpy)(?![a-z0-9])", re.IGNORECASE), "FX_REF_01"),
    (re.compile(r"(?<![a-z0-9])(?:xyz:eur|eurusd)(?![a-z0-9])", re.IGNORECASE), "FX_REF_02"),
    (re.compile(r"(?<![a-z0-9])xyz:[a-z0-9]+(?![a-z0-9])", re.IGNORECASE), "EQUITY_REF_OTHER"),
)

_KEY_TOKEN_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![a-z0-9])(btcusdt|btc)(?![a-z0-9])", re.IGNORECASE), "asset_c1"),
    (re.compile(r"(?<![a-z0-9])(ethusdt|eth)(?![a-z0-9])", re.IGNORECASE), "asset_c2"),
    (re.compile(r"(?<![a-z0-9])(solusdt|sol)(?![a-z0-9])", re.IGNORECASE), "asset_c3"),
    (re.compile(r"(?<![a-z0-9])xyz:gold(?![a-z0-9])", re.IGNORECASE), "asset_cmd1"),
    (re.compile(r"(?<![a-z0-9])xyz:silver(?![a-z0-9])", re.IGNORECASE), "asset_cmd2"),
    (re.compile(r"(?<![a-z0-9])xyz:cl(?![a-z0-9])", re.IGNORECASE), "asset_cmd3"),
    (re.compile(r"(?<![a-z0-9])xyz:jpy(?![a-z0-9])", re.IGNORECASE), "asset_fx1"),
    (re.compile(r"(?<![a-z0-9])xyz:eur(?![a-z0-9])", re.IGNORECASE), "asset_fx2"),
    (re.compile(r"(?<![a-z0-9])xyz:(?:nvda|nvidia)(?![a-z0-9])", re.IGNORECASE), "asset_eq1"),
    (re.compile(r"(?<![a-z0-9])xyz:(?:tsla|tesla)(?![a-z0-9])", re.IGNORECASE), "asset_eq2"),
    (re.compile(r"(?<![a-z0-9])xyz:(?:aapl|apple)(?![a-z0-9])", re.IGNORECASE), "asset_eq3"),
    (re.compile(r"(?<![a-z0-9])xyz:(?:amzn|amazon)(?![a-z0-9])", re.IGNORECASE), "asset_eq4"),
    (re.compile(r"(?<![a-z0-9])xyz:meta(?![a-z0-9])", re.IGNORECASE), "asset_eq5"),
    (re.compile(r"(?<![a-z0-9])xyz:(?:msft|microsoft)(?![a-z0-9])", re.IGNORECASE), "asset_eq6"),
    (re.compile(r"(?<![a-z0-9])xyz:(?:sp500|xyz100)(?![a-z0-9])", re.IGNORECASE), "asset_idx1"),
    (re.compile(r"(?<![a-z0-9])xyz:[a-z0-9]+(?![a-z0-9])", re.IGNORECASE), "asset_eqx"),
    (
        re.compile(
            r"(?<![a-z0-9])(nvda|tsla|aapl|amzn|msft|sp500|xyz100|gold|silver|wti|crude|usdjpy|eurusd)(?![a-z0-9])",
            re.IGNORECASE,
        ),
        "asset_eq",
    ),
    (
        re.compile(
            r"(?<![a-z0-9])(hyperliquid|binance|deribit|coinbase|nasdaq|nyse)(?![a-z0-9])",
            re.IGNORECASE,
        ),
        "venue",
    ),
    (re.compile(r"(?<![a-z0-9])(fomc|cpi|pce|nfp|fed)(?![a-z0-9])", re.IGNORECASE), "macro"),
)

_ISO_DATE_RE = re.compile(r"(?<![a-z0-9])\d{4}-\d{2}-\d{2}(?![a-z0-9])")
_CALENDAR_YEAR_RE = re.compile(r"(?<![a-z0-9])(?:199\d|20[1-3]\d)(?![a-z0-9])")
_AUDIT_YEAR_RE = re.compile(r"(?<![a-z0-9])20[1-3]\d(?![a-z0-9])")
_MONTH_RE = re.compile(
    r"\b(?:(?:[Jj]anuary|[Ff]ebruary|[Mm]arch|[Aa]pril|[Jj]une|[Jj]uly|[Aa]ugust|"
    r"[Ss]eptember|[Oo]ctober|[Nn]ovember|[Dd]ecember)|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec))\b"
)
_WEEKDAY_RE = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)
_DOLLAR_AMOUNT_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s?[BMKbmk]\b)?")

_BANNED_AUDIT_TERMS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso_date", _ISO_DATE_RE),
    ("calendar_year", _AUDIT_YEAR_RE),
    ("month_name", _MONTH_RE),
    ("weekday_name", _WEEKDAY_RE),
    ("dollar_amount", _DOLLAR_AMOUNT_RE),
    (
        "ticker_or_asset",
        re.compile(
            r"(?<![a-z0-9])(?:xyz:[a-z0-9]+|btcusdt|ethusdt|solusdt|btc|eth|sol|"
            r"bitcoin|ethereum|solana|nvda|nvidia|tsla|tesla|aapl|apple|"
            r"amzn|amazon|msft|microsoft|sp500|xyz100|gold|silver|wti|crude|usdjpy|eurusd)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "macro_or_venue_entity",
        re.compile(
            r"(?<![a-z0-9])(?:federal\s+reserve|fomc|powell|ecb|lagarde|boj|ueda|"
            r"cpi|pce|nonfarm|nfp|gdp|hyperliquid|binance|deribit|coinbase|"
            r"nasdaq|nyse|cme|sec|cftc|hip-?3)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
)


class DeidentificationError(ValueError):
    """Raised when packet de-identification fails or leaks banned identifiers."""


@dataclass(frozen=True, slots=True)
class LeakageAuditResult:
    """Result of auditing a de-identified packet for residual temporal or entity leakage."""

    clean: bool
    findings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DeidentifiedBundle:
    """De-identified packet plus metadata describing dropped raw fields and symbol aliases."""

    packet: MarketPacket
    dropped_raw_keys: tuple[str, ...]
    symbol_aliases: dict[str, str]


def is_raw_price_key(key: str) -> bool:
    """Return True if a feature key names an unnormalized raw price or level."""
    low = key.lower()
    if low.endswith(_RELATIVE_SUFFIXES):
        return False
    last_part = low.rsplit("_", maxsplit=1)[-1]
    return low in _RAW_PRICE_KEY_TOKENS or last_part in _RAW_PRICE_KEY_TOKENS


def _build_symbol_aliases(
    universe: tuple[str, ...],
    explicit_aliases: Mapping[str, str] | None,
) -> dict[str, str]:
    aliases: dict[str, str] = {}
    crypto_idx = 0
    equity_idx = 0
    market_idx = 0
    crypto_known = {"BTC", "ETH", "SOL", "BTCUSDT", "ETHUSDT", "SOLUSDT"}

    for sym in sorted(universe):
        if explicit_aliases and sym in explicit_aliases:
            aliases[sym] = explicit_aliases[sym]
            continue
        upper = sym.upper()
        if upper.startswith("XYZ:"):
            equity_idx += 1
            aliases[sym] = f"EQUITY_ASSET_{equity_idx:02d}"
        elif upper in crypto_known:
            crypto_idx += 1
            aliases[sym] = f"CRYPTO_ASSET_{crypto_idx:02d}"
        else:
            market_idx += 1
            aliases[sym] = f"MARKET_ASSET_{market_idx:02d}"
    return aliases


def _scrub_text(text: str, symbol_aliases: Mapping[str, str]) -> str:
    out = text
    for sym in sorted(symbol_aliases, key=len, reverse=True):
        alias = symbol_aliases[sym]
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(sym)}(?![a-z0-9])", re.IGNORECASE)
        out = pat.sub(alias, out)
    for pat, repl in _KNOWN_SYMBOL_PATTERNS:
        out = pat.sub(repl, out)
    for pat, repl in _ENTITY_REPLACEMENTS:
        out = pat.sub(repl, out)
    out = _ISO_DATE_RE.sub("PERIOD_REF", out)
    out = _CALENDAR_YEAR_RE.sub("YEAR_REF", out)
    out = _MONTH_RE.sub("MONTH_REF", out)
    out = _WEEKDAY_RE.sub("DAY_REF", out)
    out = _DOLLAR_AMOUNT_RE.sub("USD_AMOUNT_REF", out)
    return out


def _scrub_key(key: str, symbol_aliases: Mapping[str, str]) -> str:
    out = key.lower()
    for sym in sorted(symbol_aliases, key=len, reverse=True):
        alias_lower = symbol_aliases[sym].lower()
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(sym)}(?![a-z0-9])", re.IGNORECASE)
        out = pat.sub(alias_lower, out)
    for pat, repl in _KEY_TOKEN_REPLACEMENTS:
        out = pat.sub(repl, out)
    out = _AUDIT_YEAR_RE.sub("yr", out)
    out = out.replace(":", "_")
    return out


def _scrub_scalar_mapping(
    mapping: Mapping[str, ScalarValue],
    symbol_aliases: Mapping[str, str],
    *,
    drop_raw_prices: bool,
) -> tuple[dict[str, ScalarValue], list[str]]:
    cleaned: dict[str, ScalarValue] = {}
    dropped: list[str] = []
    for key, value in mapping.items():
        if drop_raw_prices and is_raw_price_key(key):
            dropped.append(key)
            continue
        new_key = _scrub_key(key, symbol_aliases)
        if new_key in cleaned:
            raise DeidentificationError(
                f"key collision after de-identification: {key!r} -> {new_key!r}"
            )
        new_val = _scrub_text(value, symbol_aliases) if isinstance(value, str) else value
        cleaned[new_key] = new_val
    return cleaned, dropped


def deidentify_packet(
    packet: MarketPacket,
    *,
    symbol_aliases: Mapping[str, str] | None = None,
) -> DeidentifiedBundle:
    """Strip dates, tickers, raw prices, and named entities, failing closed on any leak."""
    aliases = _build_symbol_aliases(packet.universe, symbol_aliases)
    if len(set(aliases.values())) != len(aliases):
        raise DeidentificationError("symbol aliases must be unique")

    shift: timedelta = SYNTHETIC_EPOCH - packet.as_of_utc
    micro, dropped_micro = _scrub_scalar_mapping(
        packet.market_microstructure, aliases, drop_raw_prices=True
    )
    exo, dropped_exo = _scrub_scalar_mapping(
        packet.structured_exogenous, aliases, drop_raw_prices=True
    )

    clean_events: list[SignalItem] = []
    for item in packet.semantic_events:
        clean_id = _scrub_key(item.signal_id, aliases)
        clean_source = _scrub_text(item.source, aliases)
        clean_summary = _scrub_text(item.summary, aliases)
        clean_payload, _ = _scrub_scalar_mapping(item.payload, aliases, drop_raw_prices=True)
        clean_events.append(
            SignalItem.build(
                signal_id=clean_id,
                source=clean_source,
                published_utc=item.published_utc + shift,
                ingested_utc=item.ingested_utc + shift,
                summary=clean_summary,
                payload=clean_payload,
            )
        )

    clean_missing = tuple(_scrub_text(src, aliases) for src in packet.missing_sources)
    clean_universe = tuple(aliases[sym] for sym in packet.universe)

    deidentified = MarketPacket.build(
        track_id=packet.track_id,
        as_of_utc=SYNTHETIC_EPOCH,
        horizon=packet.horizon,
        universe=clean_universe,
        market_microstructure=micro,
        structured_exogenous=exo,
        semantic_events=tuple(clean_events),
        missing_sources=clean_missing,
        is_deidentified=True,
    )

    audit = audit_no_leakage(deidentified)
    if not audit.clean:
        raise DeidentificationError(
            "de-identified packet failed leakage audit: " + "; ".join(audit.findings)
        )

    return DeidentifiedBundle(
        packet=deidentified,
        dropped_raw_keys=tuple(sorted([*dropped_micro, *dropped_exo])),
        symbol_aliases=aliases,
    )


def _scan_text_findings(label: str, text: str, findings: list[str]) -> None:
    for term_kind, pattern in _BANNED_AUDIT_TERMS:
        match = pattern.search(text)
        if match:
            findings.append(f"{label}:{term_kind}:{match.group(0)!r}")


def audit_no_leakage(packet: MarketPacket) -> LeakageAuditResult:
    """Audit a packet for leaked calendar dates, raw price fields, tickers, or named entities."""
    findings: list[str] = []

    if not packet.is_deidentified:
        findings.append("flag:is_deidentified_false")
    if packet.as_of_utc != SYNTHETIC_EPOCH:
        findings.append(f"timestamp:as_of_utc_not_synthetic_epoch:{packet.as_of_utc.isoformat()}")

    for sym in packet.universe:
        _scan_text_findings("universe", sym, findings)

    for section_name, mapping in (
        ("market_microstructure", packet.market_microstructure),
        ("structured_exogenous", packet.structured_exogenous),
    ):
        for key, val in mapping.items():
            if is_raw_price_key(key):
                findings.append(f"{section_name}:raw_price_key:{key!r}")
            _scan_text_findings(f"{section_name}.key[{key}]", key, findings)
            if isinstance(val, str):
                _scan_text_findings(f"{section_name}.val[{key}]", val, findings)

    for src in packet.missing_sources:
        _scan_text_findings("missing_sources", src, findings)

    for item in packet.semantic_events:
        if abs((SYNTHETIC_EPOCH - item.published_utc).days) > 365:
            findings.append(f"event[{item.signal_id}]:published_utc_unshifted")
        if abs((SYNTHETIC_EPOCH - item.ingested_utc).days) > 365:
            findings.append(f"event[{item.signal_id}]:ingested_utc_unshifted")
        _scan_text_findings(f"event[{item.signal_id}].id", item.signal_id, findings)
        _scan_text_findings(f"event[{item.signal_id}].source", item.source, findings)
        _scan_text_findings(f"event[{item.signal_id}].summary", item.summary, findings)
        for pkey, pval in item.payload.items():
            if is_raw_price_key(pkey):
                findings.append(f"event[{item.signal_id}]:raw_price_key:{pkey!r}")
            _scan_text_findings(f"event[{item.signal_id}].payload_key[{pkey}]", pkey, findings)
            if isinstance(pval, str):
                _scan_text_findings(f"event[{item.signal_id}].payload_val[{pkey}]", pval, findings)

    return LeakageAuditResult(clean=(len(findings) == 0), findings=tuple(findings))
