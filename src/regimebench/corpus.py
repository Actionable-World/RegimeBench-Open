"""Sealed corpus assembly, SHA-256 verification, and HuggingFace Parquet export."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq

from regimebench.collectors.deribit import fetch_deribit_dvol
from regimebench.collectors.hyperliquid import (
    DEFAULT_CRYPTO_SYMBOLS,
    DEFAULT_TOKENIZED_STOCK_SYMBOLS,
    HyperliquidCollector,
    align_multi_asset_bars,
)
from regimebench.counterfactuals import PerturbationCase, generate_perturbation_suite
from regimebench.deidentify import audit_no_leakage
from regimebench.schemas import Horizon, MarketPacket, StrictModel, TrackId, canonical_sha256
from regimebench.taxonomy import HORIZONS, INTRADAY_HORIZONS, RegimeState
from regimebench.tracks.base import BuiltWindowSample
from regimebench.tracks.crypto_24x7 import CRYPTO_TRACK_SPEC, build_crypto_samples
from regimebench.tracks.micro import build_intraday_track_samples
from regimebench.tracks.tokenized_equities import (
    TOKENIZED_STOCKS_TRACK_SPEC,
    build_tokenized_stock_samples,
)

SplitName = Literal["train", "test"]


class CorpusWindowRecord(StrictModel):
    """One sealed, de-identified window record inside `Replay-v1`."""

    seq_index: int
    pair_id: str
    split: SplitName
    track_id: TrackId
    horizon: Horizon
    session_bucket: str
    packet: MarketPacket
    ground_truth_state: RegimeState
    transition_realized: bool
    tail_shock_realized: bool
    forward_basket_return: float
    past_4h_return: float


class CounterfactualSuiteRecord(StrictModel):
    """Counterfactual perturbation suite attached to one `(track_id, horizon)` slice."""

    track_id: TrackId
    horizon: Horizon
    cases: tuple[PerturbationCase, ...]


class DatasetManifest(StrictModel):
    """Cryptographically sealed manifest describing a benchmark dataset release."""

    schema_version: Literal[1] = 1
    dataset_version: str
    created_utc: datetime
    tracks: tuple[TrackId, ...]
    horizons: tuple[Horizon, ...]
    source_summary: dict[str, str]
    counts: dict[str, int]
    files_sha256: dict[str, str]
    dataset_sha256: str


class SealedCorpus:
    """Loaded and SHA-256-verified benchmark corpus for offline reproducible evaluation."""

    def __init__(
        self,
        *,
        manifest: DatasetManifest,
        windows: Sequence[CorpusWindowRecord],
        counterfactuals: Sequence[CounterfactualSuiteRecord],
    ) -> None:
        self.manifest = manifest
        self.windows = tuple(windows)
        self.counterfactuals = tuple(counterfactuals)
        self._by_slice_split: dict[
            tuple[TrackId, Horizon, SplitName], tuple[CorpusWindowRecord, ...]
        ] = {}
        for tr in manifest.tracks:
            for hz in manifest.horizons:
                for sp in ("train", "test"):
                    split_val: SplitName = sp
                    subset = tuple(
                        sorted(
                            (
                                w
                                for w in self.windows
                                if w.track_id == tr and w.horizon == hz and w.split == split_val
                            ),
                            key=lambda w: w.seq_index,
                        )
                    )
                    self._by_slice_split[(tr, hz, split_val)] = subset

        self._cf_map: dict[tuple[TrackId, Horizon], tuple[PerturbationCase, ...]] = {
            (c.track_id, c.horizon): c.cases for c in self.counterfactuals
        }

    def slice_windows(
        self,
        track_id: TrackId,
        horizon: Horizon,
        split: SplitName = "test",
    ) -> tuple[CorpusWindowRecord, ...]:
        """Return chronologically ordered windows for one `(track_id, horizon, split)` slice."""
        return self._by_slice_split.get((track_id, horizon, split), ())

    def counterfactual_cases(
        self,
        track_id: TrackId,
        horizon: Horizon,
    ) -> tuple[PerturbationCase, ...]:
        """Return counterfactual perturbation cases for one `(track_id, horizon)` slice."""
        return self._cf_map.get((track_id, horizon), ())

    def all_packets_by_id(self) -> dict[str, MarketPacket]:
        """Index every packet (window + counterfactual) by `packet_id`."""
        out: dict[str, MarketPacket] = {w.packet.packet_id: w.packet for w in self.windows}
        for suite in self.counterfactuals:
            for case in suite.cases:
                out[case.perturbed_packet.packet_id] = case.perturbed_packet
        return out


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _export_parquet(records: Sequence[CorpusWindowRecord], out_path: Path) -> None:
    rows = [
        {
            "seq_index": r.seq_index,
            "pair_id": r.pair_id,
            "split": r.split,
            "track_id": r.track_id,
            "horizon": r.horizon,
            "session_bucket": r.session_bucket,
            "packet_id": r.packet.packet_id,
            "universe": list(r.packet.universe),
            "market_microstructure_json": json.dumps(
                r.packet.market_microstructure, sort_keys=True
            ),
            "structured_exogenous_json": json.dumps(r.packet.structured_exogenous, sort_keys=True),
            "semantic_events_json": json.dumps(
                [ev.model_dump(mode="json") for ev in r.packet.semantic_events]
            ),
            "ground_truth_state": r.ground_truth_state,
            "transition_realized": r.transition_realized,
            "tail_shock_realized": r.tail_shock_realized,
            "forward_basket_return": r.forward_basket_return,
            "past_4h_return": r.past_4h_return,
        }
        for r in records
    ]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, out_path)


def seal_corpus_to_dir(
    *,
    output_dir: Path,
    dataset_version: str,
    tracks: tuple[TrackId, ...],
    horizons: tuple[Horizon, ...],
    source_summary: dict[str, str],
    records: Sequence[CorpusWindowRecord],
    counterfactual_suites: Sequence[CounterfactualSuiteRecord],
    created_utc: datetime | None = None,
) -> DatasetManifest:
    """Audit zero leakage across all records, write JSONL/Parquet + manifest SHA-256."""
    for rec in records:
        audit = audit_no_leakage(rec.packet)
        if not audit.clean:
            raise ValueError(
                f"leakage detected in {rec.track_id}/{rec.horizon}/{rec.pair_id}: "
                + "; ".join(audit.findings)
            )
    for suite in counterfactual_suites:
        for case in suite.cases:
            audit = audit_no_leakage(case.perturbed_packet)
            if not audit.clean:
                raise ValueError(
                    f"leakage detected in CF {case.case_id}: " + "; ".join(audit.findings)
                )

    output_dir.mkdir(parents=True, exist_ok=True)

    windows_path = output_dir / "windows.jsonl"
    with windows_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")

    cf_path = output_dir / "counterfactuals.json"
    cf_payload = [suite.model_dump(mode="json") for suite in counterfactual_suites]
    cf_path.write_text(json.dumps(cf_payload, indent=2), encoding="utf-8")

    train_records = [r for r in records if r.split == "train"]
    test_records = [r for r in records if r.split == "test"]
    train_pq = output_dir / "train.parquet"
    test_pq = output_dir / "test.parquet"
    _export_parquet(train_records, train_pq)
    _export_parquet(test_records, test_pq)

    counts: dict[str, int] = {
        "total_windows": len(records),
        "train_windows": len(train_records),
        "test_windows": len(test_records),
        "counterfactual_cases": sum(len(s.cases) for s in counterfactual_suites),
    }
    for tr in tracks:
        for hz in horizons:
            for sp in ("train", "test"):
                counts[f"{tr}:{hz}:{sp}"] = sum(
                    1 for r in records if r.track_id == tr and r.horizon == hz and r.split == sp
                )

    files_sha256 = {
        "windows.jsonl": _file_sha256(windows_path),
        "counterfactuals.json": _file_sha256(cf_path),
        "train.parquet": _file_sha256(train_pq),
        "test.parquet": _file_sha256(test_pq),
    }
    dataset_sha256 = canonical_sha256(
        {
            "dataset_version": dataset_version,
            "files_sha256": files_sha256,
        }
    )

    manifest = DatasetManifest(
        dataset_version=dataset_version,
        created_utc=created_utc or datetime.now(tz=UTC),
        tracks=tracks,
        horizons=horizons,
        source_summary=source_summary,
        counts=counts,
        files_sha256=files_sha256,
        dataset_sha256=dataset_sha256,
    )
    (output_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def load_sealed_corpus(corpus_dir: Path, *, verify_hashes: bool = True) -> SealedCorpus:
    """Load and cryptographically verify a sealed `RegimeBench-Open` dataset directory."""
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"dataset manifest not found: {manifest_path}")
    manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    if verify_hashes:
        expected_ds_sha = canonical_sha256(
            {
                "dataset_version": manifest.dataset_version,
                "files_sha256": manifest.files_sha256,
            }
        )
        if expected_ds_sha != manifest.dataset_sha256:
            raise ValueError("dataset_sha256 mismatch in manifest.json")
        for fname, expected_hash in manifest.files_sha256.items():
            fpath = corpus_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"missing sealed dataset file: {fpath}")
            actual = _file_sha256(fpath)
            if actual != expected_hash:
                raise ValueError(f"checksum mismatch for {fname}: {actual} != {expected_hash}")

    windows: list[CorpusWindowRecord] = []
    with (corpus_dir / "windows.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                windows.append(CorpusWindowRecord.model_validate_json(stripped))

    raw_cf = json.loads((corpus_dir / "counterfactuals.json").read_text(encoding="utf-8"))
    cf_suites = tuple(CounterfactualSuiteRecord.model_validate(item) for item in raw_cf)
    return SealedCorpus(manifest=manifest, windows=windows, counterfactuals=cf_suites)


def _split_samples_to_records(
    track_id: TrackId,
    horizon: Horizon,
    samples: Sequence[BuiltWindowSample],
    *,
    test_windows_count: int,
    max_cf_base_packets: int,
    purge_gap_windows: int = 6,
    pair_origin_ts_ms: int | None = None,
) -> tuple[list[CorpusWindowRecord], CounterfactualSuiteRecord]:
    ordered = sorted(samples, key=lambda s: s.real_ts_ms)
    if len(ordered) < test_windows_count + purge_gap_windows + 60:
        raise ValueError(
            f"insufficient samples for {track_id}/{horizon}: got {len(ordered)}, "
            f"need >= {test_windows_count + purge_gap_windows + 60}"
        )
    split_cut = len(ordered) - test_windows_count
    train_end = split_cut - purge_gap_windows
    records: list[CorpusWindowRecord] = []
    test_packets: list[MarketPacket] = []

    for seq_i, sample in enumerate(ordered):
        if train_end <= seq_i < split_cut:
            # Strict embargo purge between train and test so zero forward windows overlap.
            continue
        split: SplitName = "train" if seq_i < train_end else "test"
        pair_id = (
            f"m_{((sample.real_ts_ms - pair_origin_ts_ms) // 60_000):06d}"
            if pair_origin_ts_ms is not None
            else f"step_{sample.step_index:05d}"
        )
        rec = CorpusWindowRecord(
            seq_index=seq_i,
            pair_id=pair_id,
            split=split,
            track_id=track_id,
            horizon=horizon,
            session_bucket=sample.session_bucket,
            packet=sample.deidentified_packet,
            ground_truth_state=sample.ground_truth_state,
            transition_realized=sample.transition_realized,
            tail_shock_realized=sample.tail_shock_realized,
            forward_basket_return=sample.forward_basket_return,
            past_4h_return=sample.past_4h_return,
        )
        records.append(rec)
        if split == "test":
            test_packets.append(sample.deidentified_packet)

    cf_cases = generate_perturbation_suite(
        test_packets,
        max_base_packets=max_cf_base_packets,
    )
    cf_suite = CounterfactualSuiteRecord(track_id=track_id, horizon=horizon, cases=cf_cases)
    return records, cf_suite


def collect_and_seal_replay_corpus(
    *,
    output_dir: Path,
    dataset_version: str = "replay-v1",
    lookback_days: int = 205,
    test_windows_per_slice: int = 240,
    max_cf_base_packets: int = 5,
    warmup_windows: int = 90,
    cache_dir: Path | None = None,
) -> DatasetManifest:
    """Collect public Hyperliquid & Deribit feeds and seal `Replay-v1` corpus."""
    now_ms = int(time.time() * 1000)
    # Snap end_ms to last completely closed hour (minus 1h safety margin)
    end_ms = ((now_ms // 3_600_000) - 1) * 3_600_000
    start_ms = end_ms - lookback_days * 24 * 3_600_000

    collector = HyperliquidCollector(cache_dir=cache_dir)

    crypto_raw = {
        sym: collector.fetch_hourly_candles(sym, start_ms=start_ms, end_ms=end_ms)
        for sym in DEFAULT_CRYPTO_SYMBOLS
    }
    crypto_funding = {
        sym: collector.fetch_funding_history(sym, start_ms=start_ms, end_ms=end_ms)
        for sym in DEFAULT_CRYPTO_SYMBOLS
    }
    crypto_aligned, c_min_ts = align_multi_asset_bars(crypto_raw)

    dvol_btc = fetch_deribit_dvol("BTC", start_ms=start_ms, end_ms=end_ms, cache_dir=cache_dir)
    dvol_eth = fetch_deribit_dvol("ETH", start_ms=start_ms, end_ms=end_ms, cache_dir=cache_dir)

    stock_raw = {
        sym: collector.fetch_hourly_candles(sym, start_ms=start_ms, end_ms=end_ms)
        for sym in DEFAULT_TOKENIZED_STOCK_SYMBOLS
    }
    stock_funding = {
        sym: collector.fetch_funding_history(sym, start_ms=start_ms, end_ms=end_ms)
        for sym in DEFAULT_TOKENIZED_STOCK_SYMBOLS
    }
    stock_aligned, s_min_ts = align_multi_asset_bars(stock_raw)

    all_records: list[CorpusWindowRecord] = []
    all_cfs: list[CounterfactualSuiteRecord] = []

    for horizon in HORIZONS:
        c_samples = build_crypto_samples(
            crypto_aligned,
            crypto_funding,
            dvol_btc,
            dvol_eth,
            horizon=horizon,
            warmup_windows=warmup_windows,
        )
        c_recs, c_cf = _split_samples_to_records(
            "crypto-24x7",
            horizon,
            c_samples,
            test_windows_count=test_windows_per_slice,
            max_cf_base_packets=max_cf_base_packets,
        )
        all_records.extend(c_recs)
        all_cfs.append(c_cf)

        s_samples = build_tokenized_stock_samples(
            stock_aligned,
            stock_funding,
            horizon=horizon,
            warmup_windows=warmup_windows,
        )
        s_recs, s_cf = _split_samples_to_records(
            "tokenized-stocks",
            horizon,
            s_samples,
            test_windows_count=test_windows_per_slice,
            max_cf_base_packets=max_cf_base_packets,
        )
        all_records.extend(s_recs)
        all_cfs.append(s_cf)

    c_end_ts = crypto_aligned[DEFAULT_CRYPTO_SYMBOLS[0]][-1].ts_ms
    s_end_ts = stock_aligned[DEFAULT_TOKENIZED_STOCK_SYMBOLS[0]][-1].ts_ms
    source_summary = {
        "crypto_feed": "Hyperliquid public /info (BTC, ETH, SOL) + Deribit public DVOL (BTC, ETH)",
        "tokenized_stocks_feed": (
            "Hyperliquid HIP-3 dex=xyz public /info (xyz:XYZ100, xyz:NVDA, xyz:TSLA, "
            "xyz:AAPL, xyz:META, xyz:AMZN) + US Equity Session & Macro Calendar"
        ),
        "crypto_range_utc": (
            f"{datetime.fromtimestamp(c_min_ts / 1000, tz=UTC).strftime('%Y-%m-%d')} .. "
            f"{datetime.fromtimestamp(c_end_ts / 1000, tz=UTC).strftime('%Y-%m-%d')}"
        ),
        "tokenized_stocks_range_utc": (
            f"{datetime.fromtimestamp(s_min_ts / 1000, tz=UTC).strftime('%Y-%m-%d')} .. "
            f"{datetime.fromtimestamp(s_end_ts / 1000, tz=UTC).strftime('%Y-%m-%d')}"
        ),
    }

    return seal_corpus_to_dir(
        output_dir=output_dir,
        dataset_version=dataset_version,
        tracks=("crypto-24x7", "tokenized-stocks"),
        horizons=HORIZONS,
        source_summary=source_summary,
        records=all_records,
        counterfactual_suites=all_cfs,
    )


def collect_and_seal_micro_corpus(
    *,
    output_dir: Path,
    dataset_version: str = "replay-micro-v1",
    test_windows_5m: int = 240,
    test_windows_30m: int = 240,
    test_windows_1h: int = 120,
    max_cf_base_packets: int = 5,
    cache_dir: Path | None = None,
) -> DatasetManifest:
    """Collect public Hyperliquid `1m`/`5m` feeds + Deribit DVOL and seal `Replay-Micro-v1`."""
    now_ms = int(time.time() * 1000)
    # Snap end_ms to last completed 5m boundary (minus 5m margin) so 1m, 5m grids align cleanly.
    end_ms = ((now_ms // 300_000) - 1) * 300_000
    start_1m_ms = end_ms - int(82.0 * 3_600_000)
    start_5m_ms = end_ms - int(414.0 * 3_600_000)

    collector = HyperliquidCollector(cache_dir=cache_dir)

    crypto_1m = {
        sym: collector.fetch_candles(sym, interval="1m", start_ms=start_1m_ms, end_ms=end_ms)
        for sym in DEFAULT_CRYPTO_SYMBOLS
    }
    crypto_5m = {
        sym: collector.fetch_candles(sym, interval="5m", start_ms=start_5m_ms, end_ms=end_ms)
        for sym in DEFAULT_CRYPTO_SYMBOLS
    }
    crypto_funding = {
        sym: collector.fetch_funding_history(sym, start_ms=start_5m_ms, end_ms=end_ms)
        for sym in DEFAULT_CRYPTO_SYMBOLS
    }
    crypto_1m_aligned, c1_min = align_multi_asset_bars(
        crypto_1m, bar_interval_ms=60_000, fill_forward_max_gap_bars=3
    )
    crypto_5m_aligned, c5_min = align_multi_asset_bars(
        crypto_5m, bar_interval_ms=300_000, fill_forward_max_gap_bars=3
    )

    dvol_btc = fetch_deribit_dvol("BTC", start_ms=start_5m_ms, end_ms=end_ms, cache_dir=cache_dir)
    dvol_eth = fetch_deribit_dvol("ETH", start_ms=start_5m_ms, end_ms=end_ms, cache_dir=cache_dir)

    stock_1m = {
        sym: collector.fetch_candles(sym, interval="1m", start_ms=start_1m_ms, end_ms=end_ms)
        for sym in DEFAULT_TOKENIZED_STOCK_SYMBOLS
    }
    stock_5m = {
        sym: collector.fetch_candles(sym, interval="5m", start_ms=start_5m_ms, end_ms=end_ms)
        for sym in DEFAULT_TOKENIZED_STOCK_SYMBOLS
    }
    stock_funding = {
        sym: collector.fetch_funding_history(sym, start_ms=start_5m_ms, end_ms=end_ms)
        for sym in DEFAULT_TOKENIZED_STOCK_SYMBOLS
    }
    stock_1m_aligned, s1_min = align_multi_asset_bars(
        stock_1m, bar_interval_ms=60_000, fill_forward_max_gap_bars=3
    )
    stock_5m_aligned, s5_min = align_multi_asset_bars(
        stock_5m, bar_interval_ms=300_000, fill_forward_max_gap_bars=3
    )

    pair_origin_ts_ms = min(c1_min, s1_min, c5_min, s5_min)
    all_records: list[CorpusWindowRecord] = []
    all_cfs: list[CounterfactualSuiteRecord] = []

    slice_specs: tuple[
        tuple[Horizon, int, int, int, int, int, int, int],
        ...,
    ] = (
        ("5m", 60_000, 5, 5, 120, 48, 12, test_windows_5m),
        ("30m", 300_000, 6, 6, 96, 48, 6, test_windows_30m),
        ("1h", 300_000, 12, 12, 72, 36, 4, test_windows_1h),
    )

    for (
        hz,
        bar_ms,
        win_steps,
        step_bars,
        lb_steps,
        warm,
        purge,
        n_test,
    ) in slice_specs:
        c_bars = crypto_1m_aligned if hz == "5m" else crypto_5m_aligned
        s_bars = stock_1m_aligned if hz == "5m" else stock_5m_aligned

        c_samples = build_intraday_track_samples(
            CRYPTO_TRACK_SPEC,
            c_bars,
            crypto_funding,
            horizon=hz,
            bar_interval_ms=bar_ms,
            window_steps=win_steps,
            step_bars=step_bars,
            sigma_lookback_steps=lb_steps,
            warmup_windows=warm,
            dvol_btc=dvol_btc,
            dvol_eth=dvol_eth,
        )
        c_recs, c_cf = _split_samples_to_records(
            "crypto-24x7",
            hz,
            c_samples,
            test_windows_count=n_test,
            max_cf_base_packets=max_cf_base_packets,
            purge_gap_windows=purge,
            pair_origin_ts_ms=pair_origin_ts_ms,
        )
        all_records.extend(c_recs)
        all_cfs.append(c_cf)

        s_samples = build_intraday_track_samples(
            TOKENIZED_STOCKS_TRACK_SPEC,
            s_bars,
            stock_funding,
            horizon=hz,
            bar_interval_ms=bar_ms,
            window_steps=win_steps,
            step_bars=step_bars,
            sigma_lookback_steps=lb_steps,
            warmup_windows=warm,
        )
        s_recs, s_cf = _split_samples_to_records(
            "tokenized-stocks",
            hz,
            s_samples,
            test_windows_count=n_test,
            max_cf_base_packets=max_cf_base_packets,
            purge_gap_windows=purge,
            pair_origin_ts_ms=pair_origin_ts_ms,
        )
        all_records.extend(s_recs)
        all_cfs.append(s_cf)

    c_end_ts = crypto_5m_aligned[DEFAULT_CRYPTO_SYMBOLS[0]][-1].ts_ms
    s_end_ts = stock_5m_aligned[DEFAULT_TOKENIZED_STOCK_SYMBOLS[0]][-1].ts_ms
    source_summary = {
        "crypto_feed": (
            "Hyperliquid public /info 1m + 5m bars (BTC, ETH, SOL) + funding + Deribit DVOL"
        ),
        "tokenized_stocks_feed": (
            "Hyperliquid HIP-3 dex=xyz 1m + 5m bars (xyz:XYZ100, NVDA, TSLA, AAPL, META, AMZN) "
            "+ US Session & Macro Calendar"
        ),
        "crypto_range_utc": (
            f"{datetime.fromtimestamp(c5_min / 1000, tz=UTC).strftime('%Y-%m-%d %H:%M')} .. "
            f"{datetime.fromtimestamp(c_end_ts / 1000, tz=UTC).strftime('%Y-%m-%d %H:%M')}"
        ),
        "tokenized_stocks_range_utc": (
            f"{datetime.fromtimestamp(s5_min / 1000, tz=UTC).strftime('%Y-%m-%d %H:%M')} .. "
            f"{datetime.fromtimestamp(s_end_ts / 1000, tz=UTC).strftime('%Y-%m-%d %H:%M')}"
        ),
    }

    return seal_corpus_to_dir(
        output_dir=output_dir,
        dataset_version=dataset_version,
        tracks=("crypto-24x7", "tokenized-stocks"),
        horizons=INTRADAY_HORIZONS,
        source_summary=source_summary,
        records=all_records,
        counterfactual_suites=all_cfs,
    )
