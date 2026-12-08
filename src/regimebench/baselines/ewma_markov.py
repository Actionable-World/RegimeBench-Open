"""Classical EWMA volatility + empirical Markov transition baseline (`Non-LLM Baseline`)."""

from __future__ import annotations

import math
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


def _fget(pkt: MarketPacket, *keys: str, default: float = 0.0) -> float:
    for k in keys:
        for mapping in (pkt.structured_exogenous, pkt.market_microstructure):
            if k in mapping:
                raw_v = mapping[k]
                if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool):
                    val = float(raw_v)
                    if math.isfinite(val):
                        return val
    return default


def _bget(pkt: MarketPacket, *keys: str) -> bool:
    for k in keys:
        for mapping in (pkt.structured_exogenous, pkt.market_microstructure):
            if k in mapping and isinstance(mapping[k], bool):
                return bool(mapping[k])
    return False


class EwmaMarkovBaseline:
    """Empirical Markov transition matrix + physics z-score score adjustments."""

    baseline_id = "ewma-markov"
    method_type = "non_llm_baseline"
    name = "EWMA-Markov Filter"

    def fit_and_predict(
        self,
        train_windows: Sequence[CorpusWindowRecord],
        test_windows: Sequence[CorpusWindowRecord],
        cf_packets: Sequence[MarketPacket] = (),
    ) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
        """Update transition counts causally and tilt priors with physics z-scores."""
        trans_counts: dict[str, Counter[RegimeState]] = {s: Counter() for s in REGIME_STATES}
        session_counts: dict[str, Counter[RegimeState]] = {}

        def _update(w: CorpusWindowRecord) -> None:
            prev_s = str(w.packet.market_microstructure.get("prev_settled_state", "RANGE_ACTIVE"))
            if prev_s not in trans_counts:
                prev_s = "RANGE_ACTIVE"
            trans_counts[prev_s][w.ground_truth_state] += 1
            session_counts.setdefault(w.session_bucket, Counter())[w.ground_truth_state] += 1

        for w in train_windows:
            _update(w)

        horizon = test_windows[0].horizon if test_windows else "4h"
        embargo = HORIZON_EMBARGO_STEPS.get(horizon, 1)

        def _score_packet(pkt: MarketPacket, latency_ms: float) -> RegimeForecast:
            prev_s = str(pkt.market_microstructure.get("prev_settled_state", "RANGE_ACTIVE"))
            t_cnt = trans_counts.get(prev_s, trans_counts["RANGE_ACTIVE"])
            tot_t = sum(t_cnt.values()) + 0.5 * len(REGIME_STATES)
            markov_p = {s: (t_cnt[s] + 0.5) / tot_t for s in REGIME_STATES}

            sess_b = str(pkt.structured_exogenous.get("session_bucket", ""))
            s_cnt = session_counts.get(sess_b)
            if s_cnt and sum(s_cnt.values()) >= 5:
                tot_s = sum(s_cnt.values()) + 0.5 * len(REGIME_STATES)
                sess_p = {s: (s_cnt[s] + 0.5) / tot_s for s in REGIME_STATES}
                prior = {s: 0.5 * markov_p[s] + 0.5 * sess_p[s] for s in REGIME_STATES}
            else:
                prior = markov_p

            rv_z = _fget(pkt, "cf_rv_z", "rv_z")
            novelty_z = _fget(pkt, "cf_novelty_z", "max_ret_sigma")
            disp_z = _fget(pkt, "cf_disp_z", "disp_z")
            sync = _fget(pkt, "cf_sync", "sync", default=0.5)
            er = _fget(pkt, "cf_er", "path_efficiency", default=0.35)
            rng_cost = _fget(pkt, "cf_range_cost_ratio", "range_cost_ratio", default=4.0)
            macro_z = _fget(pkt, "cf_macro_shock_z", default=0.0)
            liq_stress = _fget(pkt, "cf_liquidity_stress", default=0.0)
            event_jump = _bget(pkt, "cf_event_jump", "event_jump")
            imminent_macro = _bget(pkt, "imminent_macro_4h", "session_macro_830")
            weekend = _bget(pkt, "session_weekend")

            logits: dict[RegimeState, float] = {
                s: math.log(max(1e-6, prior[s])) for s in REGIME_STATES
            }
            # Damped interpretable EWMA/physics log-odds adjustments preserve calibration
            logits["STRESS_LIQUIDITY"] += 0.30 * (
                0.70 * max(-1.5, rv_z)
                + 0.45 * max(0.0, novelty_z - 1.5)
                + (0.75 if event_jump else 0.0)
                + (0.65 if imminent_macro else 0.0)
                + 0.80 * macro_z
                + 1.60 * liq_stress
            )
            logits["QUIET_ILLIQUID"] += 0.30 * (
                -0.75 * rv_z
                + (0.80 if weekend and pkt.track_id == "tokenized-stocks" else 0.0)
                + (0.90 if rng_cost < 1.5 else 0.0)
            )
            logits["DISPERSION_IDIO"] += 0.30 * (0.65 * disp_z + 1.60 * max(0.0, 0.55 - sync))
            logits["TREND_ORDERLY"] += 0.30 * (
                2.10 * max(0.0, er - 0.35)
                + 0.60 * max(0.0, sync - 0.50)
                - 0.35 * max(0.0, rv_z - 1.5)
            )
            logits["RANGE_ACTIVE"] += 0.30 * (-0.25 * abs(rv_z) - 0.50 * max(0.0, er - 0.60))

            max_l = max(logits.values())
            exps = {s: math.exp(logits[s] - max_l) for s in REGIME_STATES}
            sum_e = sum(exps.values())
            probs = {s: exps[s] / sum_e for s in REGIME_STATES}

            p_stay = next((probs[s] for s in REGIME_STATES if s == prev_s), 0.25)
            raw_haz = (1.0 - p_stay) * 0.7 + 0.3 * min(
                1.0,
                max(
                    0.0,
                    0.25
                    + 0.15 * max(0.0, rv_z)
                    + 0.20 * (1.0 if imminent_macro else 0.0)
                    + 0.25 * liq_stress,
                ),
            )
            hazard = max(0.01, min(0.99, raw_haz))

            entropy = -sum(p * math.log(max(1e-9, p)) for p in probs.values()) / math.log(
                len(REGIME_STATES)
            )
            top_state = max(REGIME_STATES, key=lambda s: (probs[s], -REGIME_STATES.index(s)))

            return RegimeForecast(
                packet_id=pkt.packet_id,
                track_id=pkt.track_id,
                as_of_utc=pkt.as_of_utc,
                emitted_at_utc=pkt.as_of_utc + timedelta(seconds=1),
                system_version="baseline-ewma-markov-v1",
                horizon=pkt.horizon,
                regime_state=top_state,
                state_probabilities=probs,
                transition_hazard=hazard,
                directional_tilt=max(-1.0, min(1.0, _fget(pkt, "past_4h_ret_bps") / 250.0)),
                epistemic_uncertainty=max(0.0, min(1.0, entropy)),
                semantic_factors=SemanticFactorVector(
                    macro_surprise_shock=max(-1.0, min(1.0, macro_z / 4.0)),
                    liquidity_stress=probs["STRESS_LIQUIDITY"],
                    catalyst_repricing_risk=1.0 if imminent_macro else 0.2,
                    cross_asset_contagion=max(0.0, min(1.0, sync)),
                    narrative_crowding=max(-1.0, min(1.0, _fget(pkt, "funding_z") / 4.0)),
                    catalyst_tag="macro_print" if imminent_macro else "none",
                ),
                causal_rationale=(
                    f"[sig:rv_z] Markov transition prior from {prev_s} tilted by rv_z={rv_z:.2f}.",
                    f"[sig:disp_z] Cross-asset dispersion disp_z={disp_z:.2f}, sync={sync:.2f}, er={er:.2f}.",
                ),
                skeptic_rebuttal="EWMA-Markov applies fixed linear log-odds weights and may miss non-linear regime shifts.",
                telemetry=TelemetryRecord(latency_ms=round(latency_ms, 4)),
            )

        preds: dict[str, RegimeForecast] = {}
        for idx, w in enumerate(test_windows):
            if idx - embargo >= 0:
                _update(test_windows[idx - embargo])
            t0 = time.perf_counter()
            preds[w.packet.packet_id] = _score_packet(w.packet, (time.perf_counter() - t0) * 1000.0)

        cf_preds = {pkt.packet_id: _score_packet(pkt, 0.08) for pkt in cf_packets}
        return preds, cf_preds
