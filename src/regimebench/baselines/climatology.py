"""Past-only Climatology and Session-Aware Climatology baselines (`Non-LLM Baseline`)."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from datetime import timedelta

from regimebench.corpus import CorpusWindowRecord
from regimebench.schemas import (
    MarketPacket,
    RegimeForecast,
    SemanticFactorVector,
    TelemetryRecord,
)
from regimebench.taxonomy import HORIZON_EMBARGO_STEPS, REGIME_STATES, RegimeState


def _argmax_state(probs: dict[RegimeState, float]) -> RegimeState:
    return max(REGIME_STATES, key=lambda s: (probs[s], -REGIME_STATES.index(s)))


def _smoothed_probs(counts: Counter[RegimeState], alpha: float = 0.5) -> dict[RegimeState, float]:
    total = sum(counts.values()) + alpha * len(REGIME_STATES)
    raw = {s: (counts[s] + alpha) / total for s in REGIME_STATES}
    s_tot = sum(raw.values())
    return {s: raw[s] / s_tot for s in REGIME_STATES}


class ClimatologyBaseline:
    """Expanding-window global empirical class frequencies (no session conditioning)."""

    baseline_id = "climatology"
    method_type = "non_llm_baseline"
    name = "Global Climatology (Expanding Past-Only)"

    def fit_and_predict(
        self,
        train_windows: Sequence[CorpusWindowRecord],
        test_windows: Sequence[CorpusWindowRecord],
        cf_packets: Sequence[MarketPacket] = (),
    ) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
        """Predict strictly using past settled labels (`<= step - embargo`)."""
        counts: Counter[RegimeState] = Counter()
        trans_pos = 0
        trans_tot = 0
        for w in train_windows:
            counts[w.ground_truth_state] += 1
            trans_pos += 1 if w.transition_realized else 0
            trans_tot += 1

        horizon = test_windows[0].horizon if test_windows else "4h"
        embargo = HORIZON_EMBARGO_STEPS.get(horizon, 1)

        preds: dict[str, RegimeForecast] = {}
        for idx, w in enumerate(test_windows):
            if idx - embargo >= 0:
                settled = test_windows[idx - embargo]
                counts[settled.ground_truth_state] += 1
                trans_pos += 1 if settled.transition_realized else 0
                trans_tot += 1

            t0 = time.perf_counter()
            probs = _smoothed_probs(counts)
            hazard = (trans_pos + 0.5) / (trans_tot + 1.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            preds[w.packet.packet_id] = self._build_fc(w.packet, probs, hazard, elapsed_ms)

        # Static distribution at end of test window for counterfactuals
        final_probs = _smoothed_probs(counts)
        final_hazard = (trans_pos + 0.5) / (trans_tot + 1.0)
        cf_preds = {
            pkt.packet_id: self._build_fc(pkt, final_probs, final_hazard, 0.05)
            for pkt in cf_packets
        }
        return preds, cf_preds

    def _build_fc(
        self,
        pkt: MarketPacket,
        probs: dict[RegimeState, float],
        hazard: float,
        latency_ms: float,
    ) -> RegimeForecast:
        sig_ids = sorted(pkt.valid_signal_ids())
        cite = sig_ids[0] if sig_ids else "market_state_summary"
        return RegimeForecast(
            packet_id=pkt.packet_id,
            track_id=pkt.track_id,
            as_of_utc=pkt.as_of_utc,
            emitted_at_utc=pkt.as_of_utc + timedelta(seconds=1),
            system_version="baseline-global-climatology-v1",
            horizon=pkt.horizon,
            regime_state=_argmax_state(probs),
            state_probabilities=probs,
            transition_hazard=max(0.0, min(1.0, hazard)),
            directional_tilt=0.0,
            epistemic_uncertainty=0.5,
            semantic_factors=SemanticFactorVector(
                macro_surprise_shock=0.0,
                liquidity_stress=probs["STRESS_LIQUIDITY"],
                catalyst_repricing_risk=0.0,
                cross_asset_contagion=0.0,
                narrative_crowding=0.0,
                catalyst_tag="none",
            ),
            causal_rationale=(
                f"[sig:{cite}] Expanding past-only global empirical base rate distribution.",
            ),
            skeptic_rebuttal="Stationary climatology ignores conditional volatility, session, and dispersion cues.",
            telemetry=TelemetryRecord(latency_ms=round(latency_ms, 4)),
        )


class SessionClimatologyBaseline:
    """Expanding session-bucket empirical frequencies (the Regime Index = 50.0 anchor)."""

    baseline_id = "session-climatology"
    method_type = "non_llm_baseline"
    name = "Session Climatology (Index 50.0 Anchor)"

    def fit_and_predict(
        self,
        train_windows: Sequence[CorpusWindowRecord],
        test_windows: Sequence[CorpusWindowRecord],
        cf_packets: Sequence[MarketPacket] = (),
    ) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
        """Predict empirical frequencies stratified by `session_bucket` using past data only."""
        global_counts: Counter[RegimeState] = Counter()
        bucket_counts: dict[str, Counter[RegimeState]] = {}
        bucket_trans: dict[str, list[int]] = {}  # [pos, total]
        global_trans = [0, 0]

        def _update(w: CorpusWindowRecord) -> None:
            global_counts[w.ground_truth_state] += 1
            global_trans[0] += 1 if w.transition_realized else 0
            global_trans[1] += 1
            b_c = bucket_counts.setdefault(w.session_bucket, Counter())
            b_c[w.ground_truth_state] += 1
            b_t = bucket_trans.setdefault(w.session_bucket, [0, 0])
            b_t[0] += 1 if w.transition_realized else 0
            b_t[1] += 1

        for w in train_windows:
            _update(w)

        horizon = test_windows[0].horizon if test_windows else "4h"
        embargo = HORIZON_EMBARGO_STEPS.get(horizon, 1)

        def _predict_pkt(pkt: MarketPacket, bucket: str, elapsed_ms: float) -> RegimeForecast:
            b_c = bucket_counts.get(bucket)
            if b_c and sum(b_c.values()) >= 5:
                probs = _smoothed_probs(b_c, alpha=0.5)
                bt = bucket_trans[bucket]
                hazard = (bt[0] + 0.5) / (bt[1] + 1.0)
            else:
                probs = _smoothed_probs(global_counts, alpha=0.5)
                hazard = (global_trans[0] + 0.5) / (global_trans[1] + 1.0)
            cite = (
                "session_bucket"
                if "session_bucket" in pkt.structured_exogenous
                else sorted(pkt.valid_signal_ids())[0]
            )
            return RegimeForecast(
                packet_id=pkt.packet_id,
                track_id=pkt.track_id,
                as_of_utc=pkt.as_of_utc,
                emitted_at_utc=pkt.as_of_utc + timedelta(seconds=1),
                system_version="baseline-session-climatology-v1",
                horizon=pkt.horizon,
                regime_state=_argmax_state(probs),
                state_probabilities=probs,
                transition_hazard=max(0.0, min(1.0, hazard)),
                directional_tilt=0.0,
                epistemic_uncertainty=0.5,
                semantic_factors=SemanticFactorVector(
                    macro_surprise_shock=0.0,
                    liquidity_stress=probs["STRESS_LIQUIDITY"],
                    catalyst_repricing_risk=0.0,
                    cross_asset_contagion=0.0,
                    narrative_crowding=0.0,
                    catalyst_tag="session_structure"
                    if pkt.track_id == "tokenized-stocks"
                    else "none",
                ),
                causal_rationale=(
                    f"[sig:{cite}] Expanding session-conditioned empirical base rates for bucket '{bucket}'.",
                ),
                skeptic_rebuttal="Session climatology captures structural schedules but cannot adapt to fast volatility spikes.",
                telemetry=TelemetryRecord(latency_ms=round(elapsed_ms, 4)),
            )

        preds: dict[str, RegimeForecast] = {}
        for idx, w in enumerate(test_windows):
            if idx - embargo >= 0:
                _update(test_windows[idx - embargo])
            t0 = time.perf_counter()
            preds[w.packet.packet_id] = _predict_pkt(
                w.packet, w.session_bucket, (time.perf_counter() - t0) * 1000.0
            )

        cf_preds: dict[str, RegimeForecast] = {}
        for pkt in cf_packets:
            raw_b = pkt.structured_exogenous.get("session_bucket")
            b_str = str(raw_b) if raw_b is not None else "unknown"
            cf_preds[pkt.packet_id] = _predict_pkt(pkt, b_str, 0.05)

        return preds, cf_preds
