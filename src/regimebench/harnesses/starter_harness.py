"""Open-source 2-stage reference agent harness (`Open Agent Harness` track).

Provides a clean, transparent public scaffolding pattern:
  Stage 1: Structured Evidence & Catalyst Extraction (with `[sig:<id>]` handles)
  Stage 2: Calibrated Probabilistic Synthesis + Skeptic Counter-Case
Supports any LLM via `HTTPForecastAdapter` OR an offline deterministic open
reference mode (`starter-harness-deterministic`) for CI and baseline comparisons.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from datetime import timedelta

from regimebench.adapters.llm import (
    HTTPForecastAdapter,
    extract_json_object,
    parse_llm_payload_to_forecast,
)
from regimebench.corpus import CorpusWindowRecord
from regimebench.schemas import (
    CatalystTag,
    MarketPacket,
    RegimeForecast,
    SemanticFactorVector,
    TelemetryRecord,
)
from regimebench.taxonomy import HORIZON_EMBARGO_STEPS, REGIME_STATES, RegimeState


def _fval(pkt: MarketPacket, *keys: str, default: float = 0.0) -> float:
    for k in keys:
        for mapping in (pkt.structured_exogenous, pkt.market_microstructure):
            if k in mapping:
                v = mapping[k]
                if isinstance(v, bool):
                    return 1.0 if v else 0.0
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    return float(v)
    return default


def extract_stage1_evidence(pkt: MarketPacket) -> dict[str, object]:
    """Stage 1: Deterministically extract structured evidence & citable signal handles."""
    rv_z = _fval(pkt, "cf_rv_z", "rv_z")
    rv_ratio = _fval(pkt, "rv_ratio_short_long", default=1.0)
    novelty_z = _fval(pkt, "cf_novelty_z", "max_ret_sigma", default=1.0)
    disp_z = _fval(pkt, "cf_disp_z", "disp_z")
    sync = _fval(pkt, "cf_sync", "sync", default=0.5)
    er = _fval(pkt, "cf_er", "path_efficiency", default=0.35)
    vr_cf = _fval(pkt, "cf_vr", default=1.0 + 0.4 * (er - 0.5))
    rng_cost = _fval(pkt, "cf_range_cost_ratio", "range_cost_ratio", default=4.0)
    fund_z = _fval(pkt, "funding_z")
    dvol_z = _fval(pkt, "dvol_c1_z")
    iv_rv = _fval(pkt, "iv_rv_ratio", default=1.0)
    macro_shock = _fval(pkt, "cf_macro_shock_z")
    liq_stress = _fval(pkt, "cf_liquidity_stress")
    weekend = bool(_fval(pkt, "session_weekend"))
    macro_830 = bool(_fval(pkt, "session_macro_830"))
    imm_macro = bool(_fval(pkt, "imminent_macro_4h", "imminent_macro_24h"))
    event_jump = bool(_fval(pkt, "cf_event_jump", "event_jump"))
    prev_state = str(pkt.market_microstructure.get("prev_settled_state", "RANGE_ACTIVE"))

    event_ids = [ev.signal_id for ev in pkt.semantic_events]
    return {
        "track_id": pkt.track_id,
        "horizon": pkt.horizon,
        "session_bucket": str(pkt.structured_exogenous.get("session_bucket", "unknown")),
        "prev_settled_state": prev_state,
        "rv_z": round(rv_z, 3),
        "rv_ratio_short_long": round(rv_ratio, 3),
        "novelty_z": round(novelty_z, 3),
        "disp_z": round(disp_z, 3),
        "sync": round(sync, 3),
        "path_efficiency": round(er, 3),
        "vr_proxy": round(vr_cf, 3),
        "range_cost_ratio": round(rng_cost, 3),
        "funding_z": round(fund_z, 3),
        "dvol_z": round(dvol_z, 3),
        "iv_rv_ratio": round(iv_rv, 3),
        "macro_shock_z": round(macro_shock, 3),
        "liq_stress": round(liq_stress, 3),
        "session_weekend": weekend,
        "session_macro_830": macro_830,
        "imminent_macro": imm_macro,
        "event_jump": event_jump,
        "semantic_event_ids": event_ids,
    }


def _stage2_deterministic_synthesis(
    pkt: MarketPacket,
    evidence: dict[str, object],
    latency_ms: float,
    *,
    prior_probs: dict[RegimeState, float] | None = None,
    prior_hazard: float | None = None,
) -> RegimeForecast:
    """Stage 2 (Deterministic Reference): Causal prior anchored Bayesian update + Skeptic."""
    rv_z = float(evidence["rv_z"])  # type: ignore[arg-type]
    rv_ratio = float(evidence["rv_ratio_short_long"])  # type: ignore[arg-type]
    novelty_z = float(evidence["novelty_z"])  # type: ignore[arg-type]
    disp_z = float(evidence["disp_z"])  # type: ignore[arg-type]
    sync = float(evidence["sync"])  # type: ignore[arg-type]
    er = float(evidence["path_efficiency"])  # type: ignore[arg-type]
    vr_proxy = float(evidence["vr_proxy"])  # type: ignore[arg-type]
    rng_cost = float(evidence["range_cost_ratio"])  # type: ignore[arg-type]
    dvol_z = float(evidence["dvol_z"])  # type: ignore[arg-type]
    macro_shock = float(evidence["macro_shock_z"])  # type: ignore[arg-type]
    liq_stress = float(evidence["liq_stress"])  # type: ignore[arg-type]
    weekend = bool(evidence["session_weekend"])
    macro_830 = bool(evidence["session_macro_830"])
    imm_macro = bool(evidence["imminent_macro"])
    event_jump = bool(evidence["event_jump"])
    prev_state = str(evidence["prev_settled_state"])

    if prior_probs is not None:
        scores: dict[RegimeState, float] = {
            s: math.log(max(1e-6, prior_probs[s])) for s in REGIME_STATES
        }
    elif pkt.track_id == "tokenized-stocks":
        scores = {
            "STRESS_LIQUIDITY": -1.10 + (0.60 if macro_830 else 0.0) + (0.40 if imm_macro else 0.0),
            "QUIET_ILLIQUID": -0.70 + (1.10 if weekend else 0.0),
            "DISPERSION_IDIO": -1.40,
            "TREND_ORDERLY": -1.50,
            "RANGE_ACTIVE": -0.80,
        }
    else:
        scores = {
            "STRESS_LIQUIDITY": -1.00 + (0.25 * dvol_z),
            "QUIET_ILLIQUID": -0.70 - 0.10 * max(0.0, dvol_z),
            "DISPERSION_IDIO": -1.40,
            "TREND_ORDERLY": -1.50,
            "RANGE_ACTIVE": -0.75,
        }

    # Horizon persistence weighting across sub-hour, intraday, and daily execution windows
    persist_bonus = (
        0.30 if pkt.horizon in ("5m", "30m") else (0.25 if pkt.horizon in ("1h", "4h") else 0.10)
    )
    for st in REGIME_STATES:
        if st == prev_state:
            scores[st] += persist_bonus

    tox = _fval(pkt, "toxicity_score", default=0.0)
    amihud_z = _fval(pkt, "amihud_illiq_z", default=0.0)
    temp = 0.35
    scores["STRESS_LIQUIDITY"] += temp * (
        0.75 * rv_z
        + 0.35 * max(0.0, rv_ratio - 1.1)
        + 0.40 * max(0.0, novelty_z - 1.5)
        + (0.85 if event_jump else 0.0)
        + (0.45 if imm_macro else 0.0)
        + 0.95 * macro_shock
        + 1.85 * liq_stress
        + 0.55 * max(0.0, tox - 0.55)
        + 0.30 * max(0.0, amihud_z - 1.0)
    )
    scores["QUIET_ILLIQUID"] += temp * (
        -0.85 * rv_z + (0.90 if rng_cost < 1.5 else (-0.20 if rng_cost > 8.0 else 0.0))
    )
    scores["DISPERSION_IDIO"] += temp * (
        0.80 * disp_z + 1.85 * max(0.0, 0.50 - sync) - 0.30 * max(0.0, rv_z - 1.5)
    )
    scores["TREND_ORDERLY"] += temp * (
        2.30 * max(0.0, er - 0.35)
        + 0.70 * max(0.0, vr_proxy - 1.0)
        + 0.65 * max(0.0, sync - 0.50)
        - 0.40 * max(0.0, rv_z - 1.5)
    )
    scores["RANGE_ACTIVE"] += temp * (-0.25 * abs(rv_z) - 0.55 * max(0.0, er - 0.58))

    m_score = max(scores.values())
    exps = {s: math.exp(scores[s] - m_score) for s in REGIME_STATES}
    tot = sum(exps.values())
    probs = {s: exps[s] / tot for s in REGIME_STATES}

    ranked = sorted(REGIME_STATES, key=lambda s: probs[s], reverse=True)
    top_state = ranked[0]
    runner_up = ranked[1]

    stay_prob = next((probs[s] for s in REGIME_STATES if s == prev_state), 0.25)
    base_h = prior_hazard if prior_hazard is not None else 0.35
    dyn_haz = (1.0 - stay_prob) * 0.50 + 0.50 * base_h + 0.12 * max(0.0, rv_z) + 0.25 * liq_stress
    hazard = max(0.02, min(0.98, dyn_haz))

    entropy = -sum(p * math.log(max(1e-9, p)) for p in probs.values()) / math.log(
        len(REGIME_STATES)
    )
    # Combine Shannon entropy with runner-up margin for stronger uncertainty ranking
    margin = probs[top_state] - probs[runner_up]
    uncertainty = max(0.0, min(1.0, 0.65 * entropy + 0.35 * (1.0 - margin)))

    cat_tag: CatalystTag = "none"
    if imm_macro or macro_shock > 1.0:
        cat_tag = "macro_print"
    elif pkt.track_id == "tokenized-stocks" and (weekend or macro_830):
        cat_tag = "session_structure"

    valid_ids = pkt.valid_signal_ids()
    macro_cite = (
        "scheduled_macro_catalyst"
        if "scheduled_macro_catalyst" in valid_ids
        else ("us_underlying_closed" if "us_underlying_closed" in valid_ids else "session_bucket")
    )
    rationales = (
        f"[sig:rv_z] Vol/liquidity signal rv_z={rv_z:.2f}, novelty={novelty_z:.2f}, range_cost={rng_cost:.2f}.",
        f"[sig:disp_z] Cross-asset dispersion={disp_z:.2f}, sync={sync:.2f}, path_eff={er:.2f}.",
        f"[sig:{macro_cite}] Track session & catalyst context ({evidence['session_bucket']}) with Markov anchor {prev_state}.",
    )
    skeptic = (
        f"Skeptic check: runner-up regime {runner_up} ({probs[runner_up]:.1%}) could dominate if "
        f"realized volatility or cross-asset correlation shifts past current trailing quantiles."
    )

    return RegimeForecast(
        packet_id=pkt.packet_id,
        track_id=pkt.track_id,
        as_of_utc=pkt.as_of_utc,
        emitted_at_utc=pkt.as_of_utc + timedelta(seconds=1),
        system_version="starter-harness-deterministic-v1",
        horizon=pkt.horizon,
        regime_state=top_state,
        state_probabilities=probs,
        transition_hazard=hazard,
        directional_tilt=max(-1.0, min(1.0, _fval(pkt, "past_4h_ret_bps") / 250.0)),
        epistemic_uncertainty=uncertainty,
        semantic_factors=SemanticFactorVector(
            macro_surprise_shock=max(-1.0, min(1.0, macro_shock / 4.0)),
            liquidity_stress=probs["STRESS_LIQUIDITY"],
            catalyst_repricing_risk=0.85 if imm_macro else 0.15,
            cross_asset_contagion=max(0.0, min(1.0, sync)),
            narrative_crowding=max(-1.0, min(1.0, _fval(pkt, "funding_z") / 4.0)),
            catalyst_tag=cat_tag,
        ),
        causal_rationale=rationales,
        skeptic_rebuttal=skeptic,
        telemetry=TelemetryRecord(latency_ms=round(latency_ms, 4)),
    )


class OpenStarterHarness:
    """Two-stage transparent starter harness (`Agent / Harness` category, `Open Agent Harness`)."""

    baseline_id = "starter-harness"
    method_type = "open_harness"

    def __init__(self, *, adapter: HTTPForecastAdapter | None = None) -> None:
        self.adapter = adapter
        self.name = (
            f"Open Starter Harness ({adapter.model_id})"
            if adapter is not None
            else "Open Starter Harness (2-Stage Reference)"
        )

    def predict(self, packet: MarketPacket) -> RegimeForecast:
        """Execute Stage 1 Extraction + Stage 2 Calibrated Synthesis + Skeptic Critique."""
        t0 = time.perf_counter()
        evidence = extract_stage1_evidence(packet)

        if self.adapter is None:
            return _stage2_deterministic_synthesis(
                packet, evidence, (time.perf_counter() - t0) * 1000.0
            )

        import json

        system = (
            "You are Stage 2 of the open-source RegimeBench Starter Agent Harness.\n"
            "You receive deterministic Stage-1 extracted market physics & schedule evidence "
            "plus the full point-in-time MarketPacket.\n"
            "Synthesize calibrated probabilities across the 5 mutually exclusive `regime-tax-v2` "
            "states, estimate transition hazard and epistemic uncertainty, cite signals using "
            "`[sig:<id>]`, and provide a rigorous `skeptic_rebuttal` naming the strongest alternative scenario."
        )
        user = (
            f"Stage 1 Evidence:\n{json.dumps(evidence, indent=2)}\n\n"
            f"Full MarketPacket:\n{packet.model_dump_json(indent=2)}\n\n"
            'Return ONLY JSON matching: {"state_probabilities": {...}, "transition_hazard": float, '
            '"directional_tilt": float, "epistemic_uncertainty": float, "catalyst_tag": str, '
            '"causal_rationale": ["[sig:...] ..."], "skeptic_rebuttal": "..."}'
        )
        raw_text, telemetry = self.adapter.invoke_prompts(system, user)
        parsed = extract_json_object(raw_text)
        return parse_llm_payload_to_forecast(
            parsed,
            packet,
            system_version=f"open-starter-harness-{self.adapter.model_id}",
            telemetry=telemetry,
        )

    def fit_and_predict(
        self,
        train_windows: Sequence[CorpusWindowRecord],
        test_windows: Sequence[CorpusWindowRecord],
        cf_packets: Sequence[MarketPacket] = (),
    ) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
        """Evaluate with strictly causal session empirical priors in Stage 2 (deterministic mode)."""
        if self.adapter is not None:
            preds = {w.packet.packet_id: self.predict(w.packet) for w in test_windows}
            cf_preds = {pkt.packet_id: self.predict(pkt) for pkt in cf_packets}
            return preds, cf_preds

        glob_cnt: Counter[RegimeState] = Counter()
        sess_cnt: dict[str, Counter[RegimeState]] = {}
        sess_trans: dict[str, list[int]] = {}
        glob_trans = [0, 0]

        def _update(w: CorpusWindowRecord) -> None:
            glob_cnt[w.ground_truth_state] += 1
            glob_trans[0] += 1 if w.transition_realized else 0
            glob_trans[1] += 1
            sess_cnt.setdefault(w.session_bucket, Counter())[w.ground_truth_state] += 1
            st = sess_trans.setdefault(w.session_bucket, [0, 0])
            st[0] += 1 if w.transition_realized else 0
            st[1] += 1

        for w in train_windows:
            _update(w)

        def _get_prior(bucket: str) -> tuple[dict[RegimeState, float] | None, float | None]:
            bc = sess_cnt.get(bucket)
            if bc and sum(bc.values()) >= 5:
                tot = sum(bc.values()) + 0.5 * len(REGIME_STATES)
                bt = sess_trans[bucket]
                return (
                    {s: (bc[s] + 0.5) / tot for s in REGIME_STATES},
                    (bt[0] + 0.5) / (bt[1] + 1.0),
                )
            if sum(glob_cnt.values()) >= 5:
                tot = sum(glob_cnt.values()) + 0.5 * len(REGIME_STATES)
                return (
                    {s: (glob_cnt[s] + 0.5) / tot for s in REGIME_STATES},
                    (glob_trans[0] + 0.5) / (glob_trans[1] + 1.0),
                )
            return None, None

        horizon = test_windows[0].horizon if test_windows else "4h"
        embargo = HORIZON_EMBARGO_STEPS.get(horizon, 1)

        preds = {}
        for idx, w in enumerate(test_windows):
            if idx - embargo >= 0:
                _update(test_windows[idx - embargo])
            p_pr, p_hz = _get_prior(w.session_bucket)
            t0 = time.perf_counter()
            ev = extract_stage1_evidence(w.packet)
            preds[w.packet.packet_id] = _stage2_deterministic_synthesis(
                w.packet,
                ev,
                (time.perf_counter() - t0) * 1000.0,
                prior_probs=p_pr,
                prior_hazard=p_hz,
            )

        cf_preds = {}
        for pkt in cf_packets:
            b_str = str(pkt.structured_exogenous.get("session_bucket", ""))
            p_pr, p_hz = _get_prior(b_str)
            ev = extract_stage1_evidence(pkt)
            cf_preds[pkt.packet_id] = _stage2_deterministic_synthesis(
                pkt, ev, 0.20, prior_probs=p_pr, prior_hazard=p_hz
            )
        return preds, cf_preds
