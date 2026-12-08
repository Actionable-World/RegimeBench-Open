"""Keyless public Hyperliquid `/info` collector (native crypto + HIP-3 `xyz:*` stocks)."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from regimebench.taxonomy import HourlyBar

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"

DEFAULT_CRYPTO_SYMBOLS: tuple[str, ...] = ("BTC", "ETH", "SOL")
DEFAULT_TOKENIZED_STOCK_SYMBOLS: tuple[str, ...] = (
    "xyz:XYZ100",
    "xyz:NVDA",
    "xyz:TSLA",
    "xyz:AAPL",
    "xyz:META",
    "xyz:AMZN",
)
# Roadmap v0.3 live HIP-3 commodities & macro-FX perp symbols (verified 90d history on Hyperliquid /info).
DEFAULT_COMMODITY_FX_SYMBOLS: tuple[str, ...] = (
    "xyz:GOLD",
    "xyz:SILVER",
    "xyz:CL",
    "xyz:JPY",
    "xyz:EUR",
)

# Interval-safe chunk sizes keeping each `/info` request well under 5,000 bars.
_MAX_CANDLE_CHUNK_MS = 20 * 24 * 3600 * 1000
_MAX_CANDLE_CHUNK_BY_INTERVAL: dict[str, int] = {
    "1m": 3 * 24 * 3600 * 1000,
    "3m": 9 * 24 * 3600 * 1000,
    "5m": 14 * 24 * 3600 * 1000,
    "15m": 40 * 24 * 3600 * 1000,
    "1h": _MAX_CANDLE_CHUNK_MS,
}
_MAX_FUNDING_CHUNK_MS = 25 * 24 * 3600 * 1000


@dataclass(frozen=True, slots=True)
class FundingPoint:
    """Hourly funding rate sample for a perpetual contract."""

    ts_ms: int
    funding_rate: float
    premium: float


@dataclass(frozen=True, slots=True)
class L2BookSnapshot:
    """Scale-free L2 orderbook liquidity and imbalance snapshot from Hyperliquid."""

    ts_ms: int
    coin: str
    spread_bps: float
    top5_imbalance: float
    depth_ratio: float
    microprice_tilt_bps: float


class HyperliquidCollector:
    """Resilient, chunked public collector for Hyperliquid native and HIP-3 perp markets."""

    def __init__(
        self,
        *,
        info_url: str = HYPERLIQUID_INFO_URL,
        cache_dir: Path | None = None,
        timeout_seconds: float = 20.0,
        request_pause_seconds: float = 0.15,
        max_retries: int = 4,
    ) -> None:
        self.info_url = info_url
        self.cache_dir = cache_dir
        self.timeout_seconds = timeout_seconds
        self.request_pause_seconds = request_pause_seconds
        self.max_retries = max_retries
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, kind: str, payload: Mapping[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:20]
        return self.cache_dir / f"hl_{kind}_{key}.json"

    def _post_info(self, body: Mapping[str, Any], *, cache_kind: str | None = None) -> Any:
        cache_file = self._cache_path(cache_kind, body) if cache_kind else None
        if cache_file is not None and cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "RegimeBench-Open/0.1",
            "Connection": "close",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(self.info_url, json=body, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                if cache_file is not None:
                    cache_file.write_text(json.dumps(data), encoding="utf-8")
                if self.request_pause_seconds > 0.0:
                    time.sleep(self.request_pause_seconds)
                return data
            except (httpx.HTTPError, ValueError) as exc:
                last_err = exc
                backoff = min(8.0, 0.5 * (2**attempt))
                time.sleep(backoff)

        raise RuntimeError(
            f"Hyperliquid `/info` request failed after {self.max_retries} attempts: {body!r}"
        ) from last_err

    def fetch_candles(
        self,
        coin: str,
        *,
        interval: str,
        start_ms: int,
        end_ms: int,
        use_cache: bool = True,
    ) -> list[HourlyBar]:
        """Fetch sorted, deduplicated OHLCV bars for any HL interval over `[start_ms, end_ms]`."""
        by_ts: dict[int, HourlyBar] = {}
        cursor = int(start_ms)
        target_end = int(end_ms)
        chunk_ms = _MAX_CANDLE_CHUNK_BY_INTERVAL.get(interval, _MAX_CANDLE_CHUNK_MS)

        while cursor < target_end:
            chunk_end = min(target_end, cursor + chunk_ms)
            raw = self._post_info(
                {
                    "type": "candleSnapshot",
                    "req": {
                        "coin": coin,
                        "interval": interval,
                        "startTime": cursor,
                        "endTime": chunk_end,
                    },
                },
                cache_kind=f"candles_{interval}" if use_cache else None,
            )
            if isinstance(raw, list):
                for row in raw:
                    if not isinstance(row, Mapping):
                        continue
                    ts = int(row["t"])
                    bar = HourlyBar(
                        ts_ms=ts,
                        open=float(row["o"]),
                        high=float(row["h"]),
                        low=float(row["l"]),
                        close=float(row["c"]),
                        volume=float(row["v"]),
                    )
                    by_ts[ts] = bar
            cursor = chunk_end + 1

        return [by_ts[ts] for ts in sorted(by_ts.keys())]

    def fetch_hourly_candles(
        self,
        coin: str,
        *,
        start_ms: int,
        end_ms: int,
        use_cache: bool = True,
    ) -> list[HourlyBar]:
        """Fetch sorted, deduplicated 1h OHLCV bars over `[start_ms, end_ms]`."""
        return self.fetch_candles(
            coin,
            interval="1h",
            start_ms=start_ms,
            end_ms=end_ms,
            use_cache=use_cache,
        )

    def fetch_l2_book_snapshot(self, coin: str) -> L2BookSnapshot:
        """Fetch current L2 orderbook and derive scale-free liquidity & imbalance metrics."""
        raw = self._post_info({"type": "l2Book", "coin": coin}, cache_kind=None)
        ts_ms = int(raw.get("time", int(time.time() * 1000))) if isinstance(raw, Mapping) else 0
        levels = raw.get("levels", [[], []]) if isinstance(raw, Mapping) else [[], []]
        bids = levels[0] if len(levels) >= 1 and isinstance(levels[0], list) else []
        asks = levels[1] if len(levels) >= 2 and isinstance(levels[1], list) else []
        if not bids or not asks:
            return L2BookSnapshot(
                ts_ms=ts_ms,
                coin=coin,
                spread_bps=0.0,
                top5_imbalance=0.0,
                depth_ratio=1.0,
                microprice_tilt_bps=0.0,
            )

        best_bid_px = float(bids[0]["px"])
        best_bid_sz = max(1e-9, float(bids[0]["sz"]))
        best_ask_px = float(asks[0]["px"])
        best_ask_sz = max(1e-9, float(asks[0]["sz"]))
        mid = max(1e-9, 0.5 * (best_bid_px + best_ask_px))
        spread_bps = max(0.0, ((best_ask_px - best_bid_px) / mid) * 10_000.0)

        micro_px = (best_bid_px * best_ask_sz + best_ask_px * best_bid_sz) / (
            best_bid_sz + best_ask_sz
        )
        microprice_tilt_bps = ((micro_px - mid) / mid) * 10_000.0

        bid5_notional = sum(float(lv["px"]) * float(lv["sz"]) for lv in bids[:5])
        ask5_notional = sum(float(lv["px"]) * float(lv["sz"]) for lv in asks[:5])
        tot5 = bid5_notional + ask5_notional
        top5_imbalance = (bid5_notional - ask5_notional) / tot5 if tot5 > 1e-9 else 0.0
        depth_ratio = bid5_notional / max(1e-9, ask5_notional)
        return L2BookSnapshot(
            ts_ms=ts_ms,
            coin=coin,
            spread_bps=round(spread_bps, 4),
            top5_imbalance=round(top5_imbalance, 4),
            depth_ratio=round(min(20.0, depth_ratio), 4),
            microprice_tilt_bps=round(microprice_tilt_bps, 4),
        )

    def fetch_funding_history(
        self,
        coin: str,
        *,
        start_ms: int,
        end_ms: int,
        use_cache: bool = True,
    ) -> dict[int, FundingPoint]:
        """Fetch hourly funding history keyed by canonical hour timestamp `ts_ms`."""
        out: dict[int, FundingPoint] = {}
        cursor = int(start_ms)
        target_end = int(end_ms)

        while cursor < target_end:
            chunk_end = min(target_end, cursor + _MAX_FUNDING_CHUNK_MS)
            raw = self._post_info(
                {
                    "type": "fundingHistory",
                    "coin": coin,
                    "startTime": cursor,
                    "endTime": chunk_end,
                },
                cache_kind="funding" if use_cache else None,
            )
            if isinstance(raw, list):
                for row in raw:
                    if not isinstance(row, Mapping):
                        continue
                    ts = int(row["time"])
                    # Align millisecond timestamp cleanly to exact hour boundary
                    aligned_ts = (ts // 3_600_000) * 3_600_000
                    out[aligned_ts] = FundingPoint(
                        ts_ms=aligned_ts,
                        funding_rate=float(row.get("fundingRate", 0.0)),
                        premium=float(row.get("premium", 0.0)),
                    )
            cursor = chunk_end + 1

        return out


def align_multi_asset_bars(
    raw_bars: Mapping[str, Sequence[HourlyBar]],
    *,
    bar_interval_ms: int = 3_600_000,
    fill_forward_max_gap_hours: int = 3,
    fill_forward_max_gap_bars: int | None = None,
) -> tuple[dict[str, tuple[HourlyBar, ...]], int]:
    """Align multi-asset OHLCV bars onto a contiguous common interval grid.

    Returns `(aligned_dict, min_common_ts_ms)`. Drops leading bars before all assets
    have started; short missing holes (`<= max_gap`) carry previous close
    with zero volume; longer gaps truncate to the longest recent contiguous tail or intersection.
    """
    if not raw_bars:
        raise ValueError("raw_bars cannot be empty")
    if bar_interval_ms <= 0:
        raise ValueError("bar_interval_ms must be > 0")
    max_gap = (
        fill_forward_max_gap_bars
        if fill_forward_max_gap_bars is not None
        else fill_forward_max_gap_hours
    )

    symbols = sorted(raw_bars.keys())
    maps: dict[str, dict[int, HourlyBar]] = {
        sym: {b.ts_ms: b for b in bars} for sym, bars in raw_bars.items()
    }
    first_common = max(min(m.keys()) for m in maps.values())
    last_common = min(max(m.keys()) for m in maps.values())
    if first_common >= last_common:
        raise ValueError("symbols share no overlapping time range")

    grid = list(range(first_common, last_common + 1, bar_interval_ms))
    aligned: dict[str, list[HourlyBar]] = {sym: [] for sym in symbols}

    last_bar: dict[str, HourlyBar | None] = dict.fromkeys(symbols)
    gap_streak: dict[str, int] = dict.fromkeys(symbols, 0)

    valid_indices: list[int] = []
    for idx, ts in enumerate(grid):
        all_ok = True
        temp_bars: dict[str, HourlyBar] = {}
        for sym in symbols:
            b = maps[sym].get(ts)
            if b is not None:
                last_bar[sym] = b
                gap_streak[sym] = 0
                temp_bars[sym] = b
            elif last_bar[sym] is not None and gap_streak[sym] < max_gap:
                prev = last_bar[sym]
                assert prev is not None
                gap_streak[sym] += 1
                temp_bars[sym] = HourlyBar(
                    ts_ms=ts,
                    open=prev.close,
                    high=prev.close,
                    low=prev.close,
                    close=prev.close,
                    volume=0.0,
                )
            else:
                all_ok = False
                break
        if all_ok:
            valid_indices.append(idx)
            for sym in symbols:
                aligned[sym].append(temp_bars[sym])

    if not valid_indices:
        raise ValueError("no aligned hourly bars produced across symbols")

    return ({sym: tuple(bars) for sym, bars in aligned.items()}, aligned[symbols[0]][0].ts_ms)
