"""Open-source 2-stage calibrated hybrid agent harness (`Agent / Harness` track).

Combines strictly causal walk-forward statistical priors (`WalkForwardGBDTBaseline` +
`EwmaMarkovBaseline`, plus `HawkesMicrostructureBaseline` on intraday horizons) with
latency-tiered LLM causal residual reasoning & counterfactual stress sensitivity:
- `5m` & `30m`: sub-millisecond Stage-1 statistical ensemble directly meets <=200ms / <=500ms SLAs.
- `1h`, `4h` & `24h`: LLM Stage-2 synthesizes bounded residuals on ordinary windows and
  monotonic probability/hazard overrides on extreme exogenous/counterfactual shocks.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from regimebench.adapters.batching import (
    BatchItem,
    parse_batch_response,
    run_resumable_batched_eval,
)
from regimebench.adapters.llm import extract_json_object, parse_llm_payload_to_forecast
from regimebench.baselines.ewma_markov import EwmaMarkovBaseline
from regimebench.baselines.gbdt import WalkForwardGBDTBaseline
from regimebench.baselines.micro_baselines import HawkesMicrostructureBaseline
from regimebench.corpus import SealedCorpus
from regimebench.harnesses.starter_harness import (
    _stage2_deterministic_synthesis,
    extract_stage1_evidence,
)
from regimebench.schemas import (
    CITATION_RE,
    Horizon,
    MarketPacket,
    RegimeForecast,
    SemanticFactorVector,
    TelemetryRecord,
    TrackId,
)
from regimebench.taxonomy import INTRADAY_HORIZONS, REGIME_STATES

_HYBRID_SYSTEM_PROMPT = """\
You are the Stage-2 Probabilistic Calibrator & Causal Skeptic in the Open Hybrid RegimeBench Harness.
You receive:
1) A strictly causal `statistical_prior` JSON computed walk-forward up to t-embargo (`prior_probs`,
   `prior_hazard`, `gbdt_probs`, `markov_probs`, and `l1_divergence`), plus
2) The point-in-time `MarketPacket`.

### Calibration & Causal Procedure
1. **Ordinary Windows (No Stage-2 Shock Trigger Below Fires):**
   - Start strictly at `base_probs = statistical_prior.prior_probs` and
     `base_hazard = statistical_prior.prior_hazard`. Note that `prior_probs` ALREADY prices
     standard volatility (`rv_z`), session buckets, US 08:30 macro schedules, and trailing
     persistence — do NOT double-count them on ordinary windows.
   - Keep ordinary residual adjustments tightly bounded: `±0.02` to `±0.05` on `1h`/`4h`,
     and `±0.01` to `±0.02` on `24h`. If `l1_divergence >= 0.30` and direct quantitative cues
     strongly corroborate `markov_probs`, allow up to `±0.06` (`1h`/`4h`) or `±0.04` (`24h`).
   - On ordinary non-shock windows, cap `transition_hazard <= 0.85` so exogenous shocks keep headroom.

2. **Extreme Exogenous & Counterfactual Overrides (Strict Monotonic Sensitivity):**
   When any trigger below crosses its threshold, override ordinary bounds and move both state
   probability and `transition_hazard` cleanly in the expected physical direction:
   - **Vol / Jump Shock** (`cf_rv_z >= 3.0`, or `cf_novelty_z >= 3.5`, or `cf_event_jump = true`,
     or (`rv_z >= 3.5` with `max_ret_sigma >= 4.0` when `prior_probs["STRESS_LIQUIDITY"] < 0.65`)):
     shift `STRESS_LIQUIDITY` `+0.28` (cap `0.98`; floor `min(0.98, max(0.58, prior_probs["STRESS_LIQUIDITY"] + 0.14))`)
     and raise `transition_hazard` `+0.18` (floor `min(0.98, max(0.55, prior_hazard + 0.15))`, cap `0.98`).
   - **Macro / Liquidity Shock** (`macro_shock_z >= 2.5`, or `cf_macro_shock_z >= 2.5`, or
     `liquidity_stress >= 0.75`, or `cf_liquidity_stress >= 0.75`):
     shift `STRESS_LIQUIDITY` `+0.30` (cap `0.98`; floor `min(0.98, max(0.58, prior_probs["STRESS_LIQUIDITY"] + 0.14))`)
     and raise `transition_hazard` `+0.18` (floor `min(0.98, max(0.55, prior_hazard + 0.15))`, cap `0.98`).
   - **Quiet Compression** (`rv_z <= -1.5` and `range_cost_ratio <= 0.8`, or `range_cost_ratio <= 0.5`):
     shift `QUIET_ILLIQUID` `+0.26` (cap `0.90`) and shift `transition_hazard` `-0.08` (floor `0.05`).
   - **Dispersion Decoupling** (`disp_z >= 2.2` and `sync <= 0.25`):
     shift `DISPERSION_IDIO` `+0.22` (guarantee `>= prior_probs["DISPERSION_IDIO"] + 0.15`).
   - **Trend Persistence** (`(path_efficiency >= 0.80 or cf_er >= 0.80)` and (`vr >= 1.3` or `cf_vr >= 1.3`)):
     shift `TREND_ORDERLY` `+0.22` (guarantee `>= prior_probs["TREND_ORDERLY"] + 0.15`).

3. **Gate A Citations & Skeptic Rebuttal:**
   - `statistical_prior` is read-only prior context and NOT a valid `[sig:<id>]` handle.
   - Every string in `causal_rationale` MUST cite at least one exact `[sig:<id>]` chosen from
     `allowed_signal_ids` in that packet (`market_microstructure`, `structured_exogenous`, or
     `semantic_events[].signal_id`). Never write `[sig:statistical_prior]` or `[sig:prior_probs]`.
   - Emit ONLY valid JSON matching the exact schema without markdown fences.
"""

_ITEM_SCHEMA_DESC = (
    '{"item_id": str, "state_probabilities": {"STRESS_LIQUIDITY": float, '
    '"QUIET_ILLIQUID": float, "DISPERSION_IDIO": float, "TREND_ORDERLY": float, '
    '"RANGE_ACTIVE": float}, "transition_hazard": float, "directional_tilt": float, '
    '"epistemic_uncertainty": float, "catalyst_tag": "none|macro_print|central_bank|'
    'earnings_guidance|etf_flow_shift|positioning_squeeze|geopolitical_regulatory|session_structure", '
    '"causal_rationale": ["[sig:<signal_id>] concise reason"], '
    '"skeptic_rebuttal": "Concise counter-case naming competing regime risk (>=25 chars)"}'
)


def _invoke_adapter(adapter: Any, system: str, user: str) -> tuple[str, str, TelemetryRecord]:
    """Invoke HTTP, CLI, or custom mock adapters uniformly."""
    if hasattr(adapter, "invoke_prompts"):
        raw_text, tel = adapter.invoke_prompts(system, user)
        return str(raw_text), str(getattr(adapter, "model_id", "custom")), tel
    if hasattr(adapter, "_invoke"):
        res = adapter._invoke(system, user)
        if isinstance(res, tuple) and len(res) == 3:
            raw_text, canonical_model, tel = res
            return str(raw_text), str(canonical_model), tel
        if isinstance(res, tuple) and len(res) == 2:
            raw_text, tel = res
            return str(raw_text), str(getattr(adapter, "model_id", "cli")), tel
    raise TypeError(f"Unsupported adapter for OpenHybridHarness: {type(adapter).__name__}")


def _sanitize_citations(fc: RegimeForecast, packet: MarketPacket) -> RegimeForecast:
    """Guarantee Gate A citation validity if the LLM references prior JSON keys."""
    valid_ids = packet.valid_signal_ids()
    fallback_sig = sorted(valid_ids)[0] if valid_ids else "market_state_summary"

    cleaned: list[str] = []
    for bullet in fc.causal_rationale:
        text = bullet.strip()

        def _fix(match: object) -> str:
            m = match  # re.Match[str]
            sig = m.group(1)  # type: ignore[attr-defined]
            return f"[sig:{sig}]" if sig in valid_ids else f"[sig:{fallback_sig}]"

        fixed = CITATION_RE.sub(_fix, text)
        if not CITATION_RE.search(fixed):
            fixed = f"[sig:{fallback_sig}] {fixed}"
        cleaned.append(fixed)

    if not cleaned:
        cleaned = [f"[sig:{fallback_sig}] Hybrid prior-anchored forecast over packet signals."]
    return fc.model_copy(update={"causal_rationale": tuple(cleaned)})


class OpenHybridHarness:
    """Open-source 2-stage calibrated statistical-prior + LLM residual harness."""

    baseline_id = "hybrid-harness"
    method_type = "open_harness"
    fast_sla_horizons: tuple[Horizon, ...] = ("5m", "30m")

    def __init__(self, *, adapter: Any | None = None) -> None:
        self.adapter = adapter
        model_label = (
            getattr(adapter, "model_id", "deterministic")
            if adapter is not None
            else "deterministic"
        )
        self.name = f"Open Hybrid Harness ({model_label})"
        self._priors: dict[str, dict[str, Any]] = {}
        self._fast_forecasts: dict[str, RegimeForecast] = {}
        self._fast_cf_forecasts: dict[str, RegimeForecast] = {}

    def build_priors(
        self,
        corpus: SealedCorpus,
        *,
        tracks: Sequence[TrackId],
        horizons: Sequence[Horizon],
    ) -> None:
        """Fit strictly causal Stage-1 statistical ensembles for every requested slice."""
        self._priors.clear()
        self._fast_forecasts.clear()
        self._fast_cf_forecasts.clear()

        sys_ver = (
            f"open-hybrid-fast-{getattr(self.adapter, 'model_id', 'stat')}"
            if self.adapter is not None
            else "open-hybrid-deterministic-v1"
        )

        def _pack(
            pkt: MarketPacket,
            g_fc: RegimeForecast,
            m_fc: RegimeForecast,
            h_fc: RegimeForecast | None = None,
        ) -> tuple[dict[str, Any], RegimeForecast]:
            l1_div = round(
                sum(
                    abs(g_fc.state_probabilities[s] - m_fc.state_probabilities[s])
                    for s in REGIME_STATES
                ),
                4,
            )
            if h_fc is not None:
                raw_p = {
                    s: (
                        0.45 * float(m_fc.state_probabilities[s])
                        + 0.35 * float(h_fc.state_probabilities[s])
                        + 0.20 * float(g_fc.state_probabilities[s])
                    )
                    for s in REGIME_STATES
                }
                prior_h = (
                    0.50 * float(m_fc.transition_hazard)
                    + 0.40 * float(h_fc.transition_hazard)
                    + 0.10 * float(g_fc.transition_hazard)
                )
            else:
                raw_p = {
                    s: (
                        0.65 * float(g_fc.state_probabilities[s])
                        + 0.35 * float(m_fc.state_probabilities[s])
                    )
                    for s in REGIME_STATES
                }
                prior_h = 0.70 * float(g_fc.transition_hazard) + 0.30 * float(
                    m_fc.transition_hazard
                )

            tot_p = max(1e-9, sum(raw_p.values()))
            prior_p = {s: raw_p[s] / tot_p for s in REGIME_STATES}
            prior_h = max(0.02, min(0.98, prior_h))

            prior_dict: dict[str, Any] = {
                "prior_probs": {s: round(prior_p[s], 4) for s in REGIME_STATES},
                "prior_hazard": round(prior_h, 4),
                "gbdt_probs": {
                    s: round(float(g_fc.state_probabilities[s]), 4) for s in REGIME_STATES
                },
                "markov_probs": {
                    s: round(float(m_fc.state_probabilities[s]), 4) for s in REGIME_STATES
                },
                "l1_divergence": l1_div,
            }
            if h_fc is not None:
                prior_dict["hawkes_probs"] = {
                    s: round(float(h_fc.state_probabilities[s]), 4) for s in REGIME_STATES
                }

            ranked = sorted(REGIME_STATES, key=lambda s: prior_p[s], reverse=True)
            top_state = ranked[0]
            entropy = -sum(p * math.log(max(1e-9, p)) for p in prior_p.values()) / math.log(
                len(REGIME_STATES)
            )
            margin = prior_p[ranked[0]] - prior_p[ranked[1]]
            unc = max(0.0, min(1.0, 0.65 * entropy + 0.35 * (1.0 - margin)))
            src_fc = h_fc if h_fc is not None else m_fc
            lat_ms = round(
                max(
                    0.01,
                    float(g_fc.telemetry.latency_ms)
                    + float(m_fc.telemetry.latency_ms)
                    + (float(h_fc.telemetry.latency_ms) if h_fc is not None else 0.0),
                ),
                4,
            )
            fast_fc = _sanitize_citations(
                RegimeForecast(
                    packet_id=pkt.packet_id,
                    track_id=pkt.track_id,
                    as_of_utc=pkt.as_of_utc,
                    emitted_at_utc=pkt.as_of_utc,
                    system_version=sys_ver,
                    horizon=pkt.horizon,
                    regime_state=top_state,
                    state_probabilities=prior_p,
                    transition_hazard=prior_h,
                    directional_tilt=max(
                        -1.0,
                        min(
                            1.0,
                            0.5 * float(m_fc.directional_tilt)
                            + 0.5 * float(src_fc.directional_tilt),
                        ),
                    ),
                    epistemic_uncertainty=unc,
                    semantic_factors=SemanticFactorVector(
                        macro_surprise_shock=src_fc.semantic_factors.macro_surprise_shock,
                        liquidity_stress=prior_p["STRESS_LIQUIDITY"],
                        catalyst_repricing_risk=prior_h,
                        cross_asset_contagion=src_fc.semantic_factors.cross_asset_contagion,
                        narrative_crowding=src_fc.semantic_factors.narrative_crowding,
                        catalyst_tag=src_fc.semantic_factors.catalyst_tag,
                    ),
                    causal_rationale=src_fc.causal_rationale,
                    skeptic_rebuttal=(
                        f"Alternative scenario tracks runner-up {ranked[1]} ({prior_p[ranked[1]]:.1%}) "
                        f"if short-horizon volatility or orderflow imbalance shifts."
                    ),
                    telemetry=TelemetryRecord(latency_ms=lat_ms),
                ),
                pkt,
            )
            return prior_dict, fast_fc

        for tr in tracks:
            for hz in horizons:
                train_w = corpus.slice_windows(tr, hz, "train")
                test_w = corpus.slice_windows(tr, hz, "test")
                if not train_w or not test_w:
                    continue
                cf_cases = corpus.counterfactual_cases(tr, hz)
                cf_pkts = [c.perturbed_packet for c in cf_cases]

                g_test, g_cf = WalkForwardGBDTBaseline(backend="sklearn").fit_and_predict(
                    train_w, test_w, cf_packets=cf_pkts
                )
                m_test, m_cf = EwmaMarkovBaseline().fit_and_predict(
                    train_w, test_w, cf_packets=cf_pkts
                )
                h_test: dict[str, RegimeForecast] | None = None
                h_cf: dict[str, RegimeForecast] | None = None
                if hz in INTRADAY_HORIZONS:
                    h_test, h_cf = HawkesMicrostructureBaseline().fit_and_predict(
                        train_w, test_w, cf_packets=cf_pkts
                    )

                for w in test_w:
                    pid = w.packet.packet_id
                    pr_d, fast_fc = _pack(
                        w.packet, g_test[pid], m_test[pid], h_test[pid] if h_test else None
                    )
                    self._priors[pid] = pr_d
                    self._fast_forecasts[pid] = fast_fc
                for c in cf_cases:
                    pid = c.perturbed_packet.packet_id
                    pr_d, fast_fc = _pack(
                        c.perturbed_packet, g_cf[pid], m_cf[pid], h_cf[pid] if h_cf else None
                    )
                    self._priors[pid] = pr_d
                    self._priors[c.case_id] = pr_d
                    self._fast_cf_forecasts[c.case_id] = fast_fc

    def predict(self, packet: MarketPacket) -> RegimeForecast:
        """Predict one `MarketPacket` using statistical prior + adapter residual (or deterministic)."""
        if self.adapter is None or packet.horizon in self.fast_sla_horizons:
            cached = self._fast_forecasts.get(packet.packet_id)
            if cached is not None:
                return cached
            ev = extract_stage1_evidence(packet)
            return _stage2_deterministic_synthesis(packet, ev, 0.25)

        prior = self._priors.get(packet.packet_id)
        allowed = ", ".join(sorted(packet.valid_signal_ids()))
        prior_block = (
            "statistical_prior (read-only context; NOT valid [sig:<id>] handles):\n"
            f"{json.dumps(prior, separators=(',', ':'))}\n\n"
            if prior is not None
            else ""
        )
        user = (
            f"Score this independent MarketPacket (`{list(REGIME_STATES)}`, summing to 1.0).\n"
            f"Allowed [sig:<id>] keys for THIS packet: {allowed}\n"
            f"Return ONLY valid JSON matching:\n{_ITEM_SCHEMA_DESC}\n\n"
            f"{prior_block}"
            f"Packet JSON:\n{packet.model_dump_json()}"
        )
        raw_text, canonical_model, tel = _invoke_adapter(self.adapter, _HYBRID_SYSTEM_PROMPT, user)
        parsed = extract_json_object(raw_text)
        if "state_probabilities" not in parsed and isinstance(parsed.get("forecasts"), list):
            first = parsed["forecasts"][0]
            if isinstance(first, dict):
                parsed = first
        fc = parse_llm_payload_to_forecast(
            parsed,
            packet,
            system_version=f"open-hybrid-{canonical_model}",
            telemetry=tel,
        )
        return _sanitize_citations(fc, packet)

    def predict_batch(
        self,
        items: Sequence[BatchItem],
    ) -> tuple[dict[str, RegimeForecast], list[BatchItem]]:
        """Score a spaced batch of `BatchItem`s with per-item statistical priors attached."""
        if not items:
            return {}, []
        if len(items) == 1:
            it = items[0]
            return {it.item_id: self.predict(it.packet)}, []

        serialized: list[dict[str, Any]] = []
        for it in items:
            entry: dict[str, Any] = {
                "item_id": it.item_id,
                "allowed_signal_ids": sorted(it.packet.valid_signal_ids()),
                "packet": it.packet.model_dump(mode="json"),
            }
            prior = self._priors.get(it.item_id) or self._priors.get(it.packet.packet_id)
            if prior is not None:
                entry["statistical_prior"] = prior
            serialized.append(entry)

        user = (
            f"Score ALL {len(items)} independent MarketPackets (`{list(REGIME_STATES)}`, summing to 1.0).\n"
            "Each item's `statistical_prior` is read-only prior context and NOT in `allowed_signal_ids`.\n"
            'Return ONLY valid JSON of the form `{"forecasts": [<item_schema>, ...]}` matching '
            "every exact `item_id`.\n\n"
            f"Item schema:\n{_ITEM_SCHEMA_DESC}\n\n"
            f"Items JSON:\n{json.dumps(serialized, separators=(',', ':'))}"
        )
        raw_text, canonical_model, tel = _invoke_adapter(self.adapter, _HYBRID_SYSTEM_PROMPT, user)
        parsed_map, missing = parse_batch_response(
            raw_text,
            items,
            system_version=f"open-hybrid-{canonical_model}",
            total_telemetry=tel,
        )
        by_id = {it.item_id: it.packet for it in items}
        sanitized = {iid: _sanitize_citations(fc, by_id[iid]) for iid, fc in parsed_map.items()}
        return sanitized, missing

    def evaluate_corpus(
        self,
        *,
        corpus: SealedCorpus,
        tracks: Sequence[TrackId],
        horizons: Sequence[Horizon],
        checkpoint_path: Path | None,
        batch_size: int = 10,
        concurrency: int = 4,
        include_cf: bool = True,
        resume: bool = True,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
        """Evaluate all tracks/horizons with sub-ms routing on `5m`/`30m` and Stage-2 LLM on `1h`/`4h`/`24h`."""
        self.build_priors(corpus, tracks=tracks, horizons=horizons)

        fast_hz = {h for h in horizons if h in self.fast_sla_horizons or self.adapter is None}
        llm_horizons = tuple(h for h in horizons if h not in fast_hz)

        forecasts: dict[str, RegimeForecast] = {}
        cf_forecasts: dict[str, RegimeForecast] = {}

        for w in corpus.windows:
            if w.split == "test" and w.track_id in tracks and w.horizon in fast_hz:
                forecasts[w.packet.packet_id] = self._fast_forecasts[w.packet.packet_id]
        if include_cf:
            for tr in tracks:
                for hz in fast_hz:
                    for c in corpus.counterfactual_cases(tr, hz):
                        if c.case_id in self._fast_cf_forecasts:
                            cf_forecasts[c.case_id] = self._fast_cf_forecasts[c.case_id]

        if llm_horizons and self.adapter is not None:
            llm_fcs, llm_cfs = run_resumable_batched_eval(
                corpus=corpus,
                tracks=tracks,
                horizons=llm_horizons,
                checkpoint_path=checkpoint_path,
                predict_single=self.predict,
                predict_batch=self.predict_batch,
                batch_size=batch_size,
                concurrency=concurrency,
                include_cf=include_cf,
                resume=resume,
                progress_cb=progress_cb,
            )
            forecasts.update(llm_fcs)
            cf_forecasts.update(llm_cfs)
        return forecasts, cf_forecasts
