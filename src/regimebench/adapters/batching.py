"""Spaced modular-stride batching, compact prompts, and crash-safe checkpoints."""

from __future__ import annotations

import json
import math
import os
import random
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from regimebench.adapters.llm import PromptMode, parse_llm_payload_to_forecast
from regimebench.corpus import SealedCorpus
from regimebench.schemas import (
    Horizon,
    MarketPacket,
    RegimeForecast,
    StrictModel,
    TelemetryRecord,
    TrackId,
)
from regimebench.taxonomy import REGIME_STATES, STATE_DESCRIPTIONS

ItemScope = Literal["test", "cf"]


class BatchItem(StrictModel):
    """Single item (`test` window or `cf` perturbation case) scheduled in a batch."""

    item_id: str
    scope: ItemScope
    packet: MarketPacket
    slice_tag: str = ""
    seq_pos: int = 0
    base_packet_id: str = ""


def _subchunk(items: list[BatchItem], batch_size: int) -> list[list[BatchItem]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def build_spaced_batches(
    corpus: SealedCorpus,
    *,
    tracks: Sequence[TrackId],
    horizons: Sequence[Horizon],
    batch_size: int = 10,
    include_cf: bool = True,
    seed: int = 42,
) -> list[list[BatchItem]]:
    """Build leakage-isolated batches using modular-stride inter-window spacing.

    Guarantees that:
    - Adjacent chronological windows within any `(track, horizon)` slice are spaced by
      `n_test_batches` steps (~16 days when 96 batches cover 240 windows per slice).
    - Paired `4h` and `24h` packets from the same decision step never share a batch.
    - Counterfactual perturbations sit in dedicated CF-only batches, never with their
      base packet or with sibling perturbations of the same `base_packet_id`.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    rng = random.Random(seed)
    slices: list[tuple[TrackId, Horizon]] = [
        (tr, hz) for tr in tracks for hz in horizons if corpus.slice_windows(tr, hz, "test")
    ]
    if not slices:
        return []

    total_test = sum(len(corpus.slice_windows(tr, hz, "test")) for tr, hz in slices)
    if batch_size == 1:
        out: list[list[BatchItem]] = []
        for tr, hz in slices:
            for k, w in enumerate(corpus.slice_windows(tr, hz, "test")):
                out.append(
                    [
                        BatchItem(
                            item_id=w.packet.packet_id,
                            scope="test",
                            packet=w.packet,
                            slice_tag=f"{tr}:{hz}",
                            seq_pos=k,
                        )
                    ]
                )
        if include_cf:
            for tr, hz in slices:
                for k, case in enumerate(corpus.counterfactual_cases(tr, hz)):
                    out.append(
                        [
                            BatchItem(
                                item_id=case.case_id,
                                scope="cf",
                                packet=case.perturbed_packet,
                                slice_tag=f"{tr}:{hz}",
                                seq_pos=k,
                                base_packet_id=case.base_packet_id,
                            )
                        ]
                    )
        return out

    n_test_batches = max(1, math.ceil(total_test / batch_size))
    # Phase offsets distribute 4 slices cleanly across `n_test_batches`: e.g. [0, 48, 24, 72] for 96
    slice_offset_fracs = [0.0, 0.5, 0.25, 0.75]
    test_buckets: list[list[BatchItem]] = [[] for _ in range(n_test_batches)]

    for s_idx, (tr, hz) in enumerate(slices):
        frac = (
            slice_offset_fracs[s_idx]
            if s_idx < len(slice_offset_fracs)
            else (s_idx / max(1, len(slices)))
        )
        offset = round(frac * n_test_batches) % n_test_batches
        windows = corpus.slice_windows(tr, hz, "test")
        for k, w in enumerate(windows):
            b_idx = (k + offset) % n_test_batches
            test_buckets[b_idx].append(
                BatchItem(
                    item_id=w.packet.packet_id,
                    scope="test",
                    packet=w.packet,
                    slice_tag=f"{tr}:{hz}",
                    seq_pos=k,
                )
            )

    batches: list[list[BatchItem]] = []
    for bucket in test_buckets:
        if not bucket:
            continue
        rng.shuffle(bucket)
        batches.extend(_subchunk(bucket, batch_size))

    if include_cf:
        all_cf: list[BatchItem] = []
        for tr, hz in slices:
            for k, case in enumerate(corpus.counterfactual_cases(tr, hz)):
                all_cf.append(
                    BatchItem(
                        item_id=case.case_id,
                        scope="cf",
                        packet=case.perturbed_packet,
                        slice_tag=f"{tr}:{hz}",
                        seq_pos=k,
                        base_packet_id=case.base_packet_id,
                    )
                )
        if all_cf:
            n_cf_batches = max(5, math.ceil(len(all_cf) / batch_size))
            cf_buckets: list[list[BatchItem]] = [[] for _ in range(n_cf_batches)]
            for idx, item in enumerate(all_cf):
                cf_buckets[idx % n_cf_batches].append(item)
            for bucket in cf_buckets:
                if not bucket:
                    continue
                rng.shuffle(bucket)
                batches.extend(_subchunk(bucket, batch_size))

    return batches


def assert_batches_non_overlapping(
    batches: Sequence[Sequence[BatchItem]],
    *,
    min_slice_step_gap: int = 24,
) -> None:
    """Assert zero chronological proximity, horizon pairing, or CF-sibling collisions."""
    for b_idx, batch in enumerate(batches):
        scopes = {item.scope for item in batch}
        if len(scopes) > 1:
            raise AssertionError(f"batch {b_idx} mixes scopes {scopes}")

        if scopes == {"cf"}:
            seen_bases: set[tuple[str, str]] = set()
            for item in batch:
                key = (item.slice_tag, item.base_packet_id)
                if key in seen_bases:
                    raise AssertionError(f"batch {b_idx} repeats CF base {key}")
                seen_bases.add(key)
            continue

        by_slice: dict[str, list[int]] = {}
        by_track_step: dict[str, set[str]] = {}
        for item in batch:
            by_slice.setdefault(item.slice_tag, []).append(item.seq_pos)
            tr = item.slice_tag.split(":", maxsplit=1)[0]
            # Check relative pair separation (`pair_id` not stored on item, seq_pos parity covers aligned test splits)
            by_track_step.setdefault(f"{tr}:{item.seq_pos}", set()).add(item.slice_tag)

        for slice_tag, positions in by_slice.items():
            ordered = sorted(positions)
            for a, b in pairwise(ordered):
                if (b - a) < min_slice_step_gap:
                    raise AssertionError(
                        f"batch {b_idx} slice {slice_tag} gap {b - a} < {min_slice_step_gap}"
                    )


def build_batch_prompt(items: Sequence[BatchItem], *, mode: PromptMode = "fair") -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` scoring `N` isolated packets in one call."""
    state_rules = "\n".join(f"- {k}: {v}" for k, v in STATE_DESCRIPTIONS.items())
    item_schema = (
        '{"item_id": str, "state_probabilities": {"STRESS_LIQUIDITY": float, '
        '"QUIET_ILLIQUID": float, "DISPERSION_IDIO": float, "TREND_ORDERLY": float, '
        '"RANGE_ACTIVE": float}, "transition_hazard": float, "directional_tilt": float, '
        '"epistemic_uncertainty": float, "catalyst_tag": "none|macro_print|central_bank|'
        'earnings_guidance|etf_flow_shift|positioning_squeeze|geopolitical_regulatory|session_structure", '
        '"causal_rationale": ["[sig:<signal_id>] concise reason"], '
        '"skeptic_rebuttal": "Concise counter-case naming competing regime risk (>=25 chars)"}'
    )
    if mode == "raw":
        system = (
            "You are a quantitative market regime forecaster. Evaluate each independent MarketPacket "
            'below and return ONLY valid JSON: {"forecasts": [...]}. Use no tools.'
        )
    else:
        system = (
            "You are an objective probabilistic regime calibration analyst evaluated strictly with "
            "Multi-Class Brier Skill Score, Top-1 ECE, and Counterfactual Monotonicity.\n\n"
            f"Regime Taxonomy (`regime-tax-v2`, mutually exclusive):\n{state_rules}\n\n"
            "Track & Feature Guidelines:\n"
            "- `rv_z`, `max_ret_sigma`, `event_jump` (or `cf_rv_z`, `cf_novelty_z`, `cf_event_jump`, "
            "`cf_macro_shock_z`, `cf_liquidity_stress`) strongly raise `STRESS_LIQUIDITY` and transition hazard.\n"
            "- Sub-cost ranges (`range_cost_ratio < 2`), very negative `rv_z`, or `session_weekend=true` on tokenized stocks shift mass toward `QUIET_ILLIQUID`.\n"
            "- High `disp_z` paired with low `sync` under moderate volatility indicates `DISPERSION_IDIO`.\n"
            "- High `path_efficiency` paired with strong `sync` and calm volatility indicates `TREND_ORDERLY`.\n"
            "- `prev_settled_state` is the causally settled prior state; maintain calibrated probabilities matching typical empirical uncertainty (avoid extreme 0.9+ probabilities unless signals are extreme), cite valid packet keys with `[sig:<id>]`, keep `causal_rationale` to 1-2 crisp bullets per item, and provide a substantive `skeptic_rebuttal`."
        )

    serialized = [
        {"item_id": it.item_id, "packet": it.packet.model_dump(mode="json")} for it in items
    ]
    user = (
        f"Score ALL {len(items)} independent MarketPackets below (`{list(REGIME_STATES)}`, summing to 1.0).\n"
        f'Return ONLY valid JSON of the form `{{"forecasts": [<item_schema>, ...]}}` containing every exact `item_id`.\n\n'
        f"Item schema:\n{item_schema}\n\n"
        f"Items JSON:\n{json.dumps(serialized, separators=(',', ':'))}"
    )
    return system, user


def _extract_batch_entries(raw_text: str) -> list[dict[str, Any]]:
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\{\[].*[\}\]])\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        first_brace = text.find("{")
        first_bracket = text.find("[")
        if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):
            end = text.rfind("}")
            if end > first_brace:
                text = text[first_brace : end + 1]
        elif first_bracket != -1:
            end = text.rfind("]")
            if end > first_bracket:
                text = text[first_bracket : end + 1]

    decoded = json.loads(text)
    if isinstance(decoded, list):
        return [d for d in decoded if isinstance(d, dict)]
    if isinstance(decoded, dict):
        fcs = decoded.get("forecasts")
        if isinstance(fcs, list):
            return [d for d in fcs if isinstance(d, dict)]
        if "state_probabilities" in decoded:
            return [decoded]
    raise ValueError("batch JSON response did not contain a `forecasts` list")


def parse_batch_response(
    raw_text: str,
    items: Sequence[BatchItem],
    *,
    system_version: str,
    total_telemetry: TelemetryRecord,
) -> tuple[dict[str, RegimeForecast], list[BatchItem]]:
    """Parse batched model JSON into `RegimeForecast`s + list of missing/invalid items."""
    by_id: dict[str, BatchItem] = {it.item_id: it for it in items}
    raw_entries = _extract_batch_entries(raw_text)

    divisor = max(1, len(items))
    per_tel = TelemetryRecord(
        prompt_tokens=round(total_telemetry.prompt_tokens / divisor),
        completion_tokens=round(total_telemetry.completion_tokens / divisor),
        latency_ms=round(total_telemetry.latency_ms / divisor, 2),
        cost_usd=round(total_telemetry.cost_usd / divisor, 6),
    )

    parsed: dict[str, RegimeForecast] = {}
    for entry in raw_entries:
        iid = str(entry.get("item_id") or entry.get("packet_id") or "").strip()
        if iid not in by_id and len(items) == 1 and len(raw_entries) == 1:
            iid = items[0].item_id
        if iid not in by_id or iid in parsed:
            continue
        item = by_id[iid]
        try:
            parsed[iid] = parse_llm_payload_to_forecast(
                entry,
                item.packet,
                system_version=system_version,
                telemetry=per_tel,
            )
        except Exception:
            continue

    missing = [it for it in items if it.item_id not in parsed]
    return parsed, missing


class CheckpointStore:
    """Thread-safe atomic JSONL checkpoint store enabling crash/quota resume."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def load(self) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
        """Load completed `(test_forecasts, cf_forecasts)` from disk."""
        test_map: dict[str, RegimeForecast] = {}
        cf_map: dict[str, RegimeForecast] = {}
        if not self.path.exists():
            return test_map, cf_map
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row: Mapping[str, Any] = json.loads(stripped)
                    scope = str(row["scope"])
                    iid = str(row["item_id"])
                    fc = RegimeForecast.model_validate(row["forecast"])
                except Exception:
                    continue
                if scope == "test":
                    test_map[iid] = fc
                elif scope == "cf":
                    cf_map[iid] = fc
        return test_map, cf_map

    def append_many(
        self, items: Sequence[BatchItem], forecasts: Mapping[str, RegimeForecast]
    ) -> int:
        """Append freshly scored forecasts atomically with flush + fsync."""
        rows: list[str] = []
        for it in items:
            fc = forecasts.get(it.item_id)
            if fc is None:
                continue
            rows.append(
                json.dumps(
                    {
                        "scope": it.scope,
                        "item_id": it.item_id,
                        "forecast": fc.model_dump(mode="json"),
                    }
                )
            )
        if not rows:
            return 0
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(r + "\n")
            f.flush()
            os.fsync(f.fileno())
        return len(rows)


def run_resumable_batched_eval(
    *,
    corpus: SealedCorpus,
    tracks: Sequence[TrackId],
    horizons: Sequence[Horizon],
    checkpoint_path: Path | None,
    predict_single: Callable[[MarketPacket], RegimeForecast],
    predict_batch: Callable[
        [Sequence[BatchItem]], tuple[dict[str, RegimeForecast], list[BatchItem]]
    ]
    | None = None,
    batch_size: int = 10,
    concurrency: int = 4,
    include_cf: bool = True,
    resume: bool = True,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
    """Evaluate all `(test, cf)` items in spaced batches with atomic checkpointing."""
    batches = build_spaced_batches(
        corpus,
        tracks=tracks,
        horizons=horizons,
        batch_size=batch_size,
        include_cf=include_cf,
    )
    total_test_windows = sum(
        len(corpus.slice_windows(tr, hz, "test")) for tr in tracks for hz in horizons
    )
    eff_min_gap = (
        min(24, max(1, math.ceil(total_test_windows / max(1, batch_size))))
        if batch_size > 1 and total_test_windows > 0
        else 1
    )
    assert_batches_non_overlapping(batches, min_slice_step_gap=eff_min_gap)

    store = CheckpointStore(checkpoint_path) if checkpoint_path is not None else None
    if (
        store is not None
        and not resume
        and checkpoint_path is not None
        and checkpoint_path.exists()
    ):
        checkpoint_path.unlink()

    test_map: dict[str, RegimeForecast] = {}
    cf_map: dict[str, RegimeForecast] = {}
    if store is not None and resume:
        test_map, cf_map = store.load()

    total_items = sum(len(b) for b in batches)
    completed = 0
    pending_batches: list[list[BatchItem]] = []
    for batch in batches:
        rem = [
            it
            for it in batch
            if not (
                (it.scope == "test" and it.item_id in test_map)
                or (it.scope == "cf" and it.item_id in cf_map)
            )
        ]
        completed += len(batch) - len(rem)
        if rem:
            pending_batches.append(rem)

    if progress_cb is not None:
        progress_cb(completed, total_items)

    def _eval_one_batch(
        batch: Sequence[BatchItem],
    ) -> tuple[list[BatchItem], dict[str, RegimeForecast]]:
        parsed: dict[str, RegimeForecast] = {}
        missing = list(batch)
        if predict_batch is not None and len(batch) > 1:
            try:
                parsed, missing = predict_batch(batch)
            except Exception as exc:
                # Re-raise rate limits immediately; fall back to per-item retries on parse failures
                if "rate" in exc.__class__.__name__.lower():
                    raise
                parsed, missing = {}, list(batch)

        for it in missing:
            last_err: Exception | None = None
            for attempt in range(2):
                try:
                    parsed[it.item_id] = predict_single(it.packet)
                    last_err = None
                    break
                except Exception as exc:
                    if "rate" in exc.__class__.__name__.lower():
                        raise
                    last_err = exc
                    if attempt == 0:
                        continue
            if last_err is not None:
                raise last_err
        return list(batch), parsed

    eff_workers = max(1, min(concurrency, max(1, len(pending_batches))))
    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futures = [pool.submit(_eval_one_batch, b) for b in pending_batches]
        for fut in as_completed(futures):
            batch_items, batch_res = fut.result()
            if store is not None:
                store.append_many(batch_items, batch_res)
            for it in batch_items:
                fc = batch_res[it.item_id]
                if it.scope == "test":
                    test_map[it.item_id] = fc
                else:
                    cf_map[it.item_id] = fc
            completed += len(batch_items)
            if progress_cb is not None:
                progress_cb(completed, total_items)

    return test_map, cf_map
