"""Keyless public Deribit DVOL implied volatility index collector."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import httpx

DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
_MAX_DVOL_CHUNK_MS = 28 * 24 * 3600 * 1000


def fetch_deribit_dvol(
    currency: Literal["BTC", "ETH"],
    *,
    start_ms: int,
    end_ms: int,
    cache_dir: Path | None = None,
    timeout_seconds: float = 20.0,
    max_retries: int = 3,
) -> dict[int, float]:
    """Fetch hourly Deribit DVOL close index keyed by aligned `ts_ms`.

    Returns empty dict gracefully on transient upstream failure if caller wishes to mark
    `deribit_dvol` in `missing_sources` during live snapshots.
    """
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    out: dict[int, float] = {}
    cursor = int(start_ms)
    target_end = int(end_ms)

    while cursor < target_end:
        chunk_end = min(target_end, cursor + _MAX_DVOL_CHUNK_MS)
        params = {
            "currency": currency,
            "start_timestamp": cursor,
            "end_timestamp": chunk_end,
            "resolution": 3600,
        }
        cache_file: Path | None = None
        if cache_dir is not None:
            digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()[
                :20
            ]
            cache_file = cache_dir / f"deribit_dvol_{currency}_{digest}.json"

        payload: Mapping[str, object] | None = None
        if cache_file is not None and cache_file.exists():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            for attempt in range(max_retries):
                try:
                    with httpx.Client(timeout=timeout_seconds) as client:
                        resp = client.get(
                            DERIBIT_DVOL_URL,
                            params=params,
                            headers={"User-Agent": "RegimeBench-Open/0.1"},
                        )
                        resp.raise_for_status()
                        payload = resp.json()
                    if cache_file is not None and payload is not None:
                        cache_file.write_text(json.dumps(payload), encoding="utf-8")
                    time.sleep(0.15)
                    break
                except (httpx.HTTPError, ValueError):
                    if attempt == max_retries - 1:
                        payload = None
                    else:
                        time.sleep(0.5 * (2**attempt))

        if isinstance(payload, Mapping):
            result = payload.get("result")
            if isinstance(result, Mapping):
                rows = result.get("data")
                if isinstance(rows, list):
                    for row in rows:
                        if isinstance(row, list) and len(row) >= 5:
                            ts = (int(row[0]) // 3_600_000) * 3_600_000
                            close_val = float(row[4])
                            out[ts] = close_val

        cursor = chunk_end + 1

    return out
