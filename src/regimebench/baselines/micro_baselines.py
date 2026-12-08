"""Sub-millisecond intraday & microstructure algorithms (`HawkesMicrostructureBaseline`, `MultiHorizonRidgeBaseline`)."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from regimebench.baselines.ewma_markov import _bget, _fget
from regimebench.baselines.gbdt import _extract_feature_vector
from regimebench.corpus import CorpusWindowRecord
from regimebench.schemas import (
    MarketPacket,
    RegimeForecast,
    SemanticFactorVector,
    TelemetryRecord,
)
from regimebench.taxonomy import HORIZON_EMBARGO_STEPS, REGIME_STATES, RegimeState

_HAWKES_DECAY: dict[str, float] = {
    "5m": 0.55,
    "30m": 0.45,
    "1h": 0.35,
    "4h": 0.25,
    "24h": 0.20,
}


def _safe_cite(pkt: MarketPacket, preferred: str, fallback: str = "rv_z") -> str:
    valid = pkt.valid_signal_ids()
    if preferred in valid:
        return preferred
    if fallback in valid:
        return fallback
    return sorted(valid)[0] if valid else "market_state_summary"


class HawkesMicrostructureBaseline:
    """Self-exciting Hawkes intensity + orderflow imbalance filter (`Non-LLM Algorithm`)."""

    baseline_id = "hawkes-micro"
    method_type = "non_llm_algorithm"
    name = "Hawkes Intensity & OFI Filter"

    def fit_and_predict(
        self,
        train_windows: Sequence[CorpusWindowRecord],
        test_windows: Sequence[CorpusWindowRecord],
        cf_packets: Sequence[MarketPacket] = (),
    ) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
        """Maintain causal Hawkes stress intensity + Markov/session log-odds."""
        trans_counts: dict[str, Counter[RegimeState]] = {s: Counter() for s in REGIME_STATES}
        session_counts: dict[str, Counter[RegimeState]] = {}
        horizon = test_windows[0].horizon if test_windows else "5m"
        decay = _HAWKES_DECAY.get(horizon, 0.35)
        intensity = 0.25

        def _update(w: CorpusWindowRecord) -> None:
            nonlocal intensity
            prev_s = str(w.packet.market_microstructure.get("prev_settled_state", "RANGE_ACTIVE"))
            if prev_s not in trans_counts:
                prev_s = "RANGE_ACTIVE"
            trans_counts[prev_s][w.ground_truth_state] += 1
            session_counts.setdefault(w.session_bucket, Counter())[w.ground_truth_state] += 1
            shock = 1.0 if w.ground_truth_state == "STRESS_LIQUIDITY" else 0.0
            tox = _fget(w.packet, "toxicity_score", default=0.2)
            intensity = decay * intensity + (1.0 - decay) * (0.65 * shock + 0.35 * tox)

        for w in train_windows:
            _update(w)

        embargo = HORIZON_EMBARGO_STEPS.get(horizon, 1)

        def _score_packet(pkt: MarketPacket, intensity_val: float) -> RegimeForecast:
            t0 = time.perf_counter()
            prev_s = str(pkt.market_microstructure.get("prev_settled_state", "RANGE_ACTIVE"))
            t_cnt = trans_counts.get(prev_s, trans_counts["RANGE_ACTIVE"])
            tot_t = sum(t_cnt.values()) + 0.5 * len(REGIME_STATES)
            markov_p = {s: (t_cnt[s] + 0.5) / tot_t for s in REGIME_STATES}

            sess_b = str(pkt.structured_exogenous.get("session_bucket", ""))
            s_cnt = session_counts.get(sess_b)
            if s_cnt and sum(s_cnt.values()) >= 5:
                tot_s = sum(s_cnt.values()) + 0.5 * len(REGIME_STATES)
                sess_p = {s: (s_cnt[s] + 0.5) / tot_s for s in REGIME_STATES}
                prior = {s: 0.55 * markov_p[s] + 0.45 * sess_p[s] for s in REGIME_STATES}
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

            ofi_z = _fget(pkt, "ofi_proxy_z", default=0.0)
            pk_ratio = _fget(pkt, "parkinson_vol_ratio", default=1.0)
            amihud_z = _fget(pkt, "amihud_illiq_z", default=0.0)
            micro_jump = _fget(pkt, "micro_jump_rate", default=0.0)
            tox = _fget(pkt, "toxicity_score", default=0.25)

            logits: dict[RegimeState, float] = {
                s: math.log(max(1e-6, prior[s])) for s in REGIME_STATES
            }
            # Mild persistence hysteresis keeps fast micro turnover controlled
            logits[prev_s if prev_s in logits else "RANGE_ACTIVE"] += 0.22

            logits["STRESS_LIQUIDITY"] += 0.32 * (
                0.65 * max(-1.5, rv_z)
                + 0.45 * (intensity_val - 0.25) * 2.5
                + 0.45 * max(0.0, novelty_z - 1.5)
                + 0.45 * max(0.0, amihud_z - 0.5)
                + 0.55 * max(0.0, pk_ratio - 1.15)
                + 0.70 * max(0.0, tox - 0.45)
                + 0.65 * micro_jump
                + (0.75 if event_jump else 0.0)
                + (0.55 if imminent_macro else 0.0)
                + 0.85 * macro_z
                + 1.65 * liq_stress
            )
            logits["QUIET_ILLIQUID"] += 0.32 * (
                -0.75 * rv_z
                - 0.45 * max(0.0, pk_ratio - 1.0)
                - 0.35 * max(0.0, tox - 0.4)
                + (0.70 if weekend and pkt.track_id == "tokenized-stocks" else 0.0)
                + (0.95 if rng_cost < 1.5 else 0.0)
            )
            logits["DISPERSION_IDIO"] += 0.32 * (
                0.65 * disp_z + 1.55 * max(0.0, 0.55 - sync) + 0.15 * abs(ofi_z)
            )
            logits["TREND_ORDERLY"] += 0.32 * (
                2.05 * max(0.0, er - 0.35)
                + 0.60 * max(0.0, sync - 0.50)
                + 0.20 * min(2.0, abs(ofi_z))
                - 0.35 * max(0.0, rv_z - 1.5)
            )
            logits["RANGE_ACTIVE"] += 0.32 * (-0.25 * abs(rv_z) - 0.45 * max(0.0, er - 0.60))

            max_l = max(logits.values())
            exps = {s: math.exp(logits[s] - max_l) for s in REGIME_STATES}
            sum_e = sum(exps.values())
            probs = {s: exps[s] / sum_e for s in REGIME_STATES}

            p_stay = next((probs[s] for s in REGIME_STATES if s == prev_s), 0.25)
            raw_haz = (1.0 - p_stay) * 0.65 + 0.35 * min(
                1.0,
                max(
                    0.05,
                    0.20 + 0.25 * intensity_val + 0.12 * max(0.0, rv_z) + 0.25 * liq_stress,
                ),
            )
            hazard = max(0.01, min(0.99, raw_haz))
            entropy = -sum(p * math.log(max(1e-9, p)) for p in probs.values()) / math.log(
                len(REGIME_STATES)
            )
            top_state = max(REGIME_STATES, key=lambda s: (probs[s], -REGIME_STATES.index(s)))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            sig1 = _safe_cite(pkt, "toxicity_score", "rv_z")
            sig2 = _safe_cite(pkt, "ofi_proxy_z", "disp_z")

            return RegimeForecast(
                packet_id=pkt.packet_id,
                track_id=pkt.track_id,
                as_of_utc=pkt.as_of_utc,
                emitted_at_utc=pkt.as_of_utc + timedelta(seconds=1),
                system_version="baseline-hawkes-micro-v1",
                horizon=pkt.horizon,
                regime_state=top_state,
                state_probabilities=probs,
                transition_hazard=hazard,
                directional_tilt=max(
                    -1.0,
                    min(
                        1.0,
                        _fget(pkt, "past_window_ret_bps", "past_4h_ret_bps") / 120.0
                        + 0.15 * max(-1.0, min(1.0, ofi_z / 2.5)),
                    ),
                ),
                epistemic_uncertainty=max(0.0, min(1.0, entropy)),
                semantic_factors=SemanticFactorVector(
                    macro_surprise_shock=max(-1.0, min(1.0, macro_z / 4.0)),
                    liquidity_stress=probs["STRESS_LIQUIDITY"],
                    catalyst_repricing_risk=1.0 if imminent_macro else min(1.0, tox),
                    cross_asset_contagion=max(0.0, min(1.0, sync)),
                    narrative_crowding=max(-1.0, min(1.0, _fget(pkt, "funding_z") / 4.0)),
                    catalyst_tag="macro_print" if imminent_macro else "none",
                ),
                causal_rationale=(
                    f"[sig:{sig1}] Hawkes intensity={intensity_val:.2f}, tox={tox:.2f}, rv_z={rv_z:.2f}.",
                    f"[sig:{sig2}] Micro orderflow ofi_z={ofi_z:.2f}, er={er:.2f}, prev={prev_s}.",
                ),
                skeptic_rebuttal="Self-exciting Hawkes filter can over-extrapolate brief liquidity bursts if mean-reversion dominates.",
                telemetry=TelemetryRecord(latency_ms=round(elapsed_ms, 4)),
            )

        preds: dict[str, RegimeForecast] = {}
        for idx, w in enumerate(test_windows):
            if idx - embargo >= 0:
                _update(test_windows[idx - embargo])
            local_tox = _fget(w.packet, "toxicity_score", default=0.25)
            local_int = max(0.0, min(1.0, 0.7 * intensity + 0.3 * local_tox))
            preds[w.packet.packet_id] = _score_packet(w.packet, local_int)

        cf_preds: dict[str, RegimeForecast] = {}
        for pkt in cf_packets:
            liq_s = _fget(pkt, "cf_liquidity_stress", "cf_rv_z", default=0.0)
            cf_int = max(intensity, min(1.0, 0.3 + 0.2 * max(0.0, liq_s)))
            cf_preds[pkt.packet_id] = _score_packet(pkt, cf_int)

        return preds, cf_preds


class MultiHorizonRidgeBaseline:
    """Expanding L2-regularized multinomial Logistic Regression (`Non-LLM Algorithm`)."""

    baseline_id = "intraday-ridge"
    method_type = "non_llm_algorithm"

    def __init__(self, *, refit_interval: int = 40, c_reg: float = 0.5) -> None:
        self.refit_interval = refit_interval
        self.c_reg = c_reg
        self.name = "Walk-Forward Regularized Logistic (L2)"

    def _fit_models(
        self,
        X: np.ndarray[Any, Any],
        y_state: np.ndarray[Any, Any],
        y_trans: np.ndarray[Any, Any],
    ) -> tuple[StandardScaler, LogisticRegression | None, LogisticRegression | None]:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        clf_s: LogisticRegression | None = None
        if len(set(y_state.tolist())) >= 2:
            clf_s = LogisticRegression(C=self.c_reg, max_iter=300)
            clf_s.fit(X_scaled, y_state)
        clf_t: LogisticRegression | None = None
        if len(set(y_trans.tolist())) >= 2:
            clf_t = LogisticRegression(C=self.c_reg, max_iter=300)
            clf_t.fit(X_scaled, y_trans)
        return scaler, clf_s, clf_t

    def fit_and_predict(
        self,
        train_windows: Sequence[CorpusWindowRecord],
        test_windows: Sequence[CorpusWindowRecord],
        cf_packets: Sequence[MarketPacket] = (),
    ) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
        """Fit expanding standardized L2 logistic models with zero future leakage."""
        state_to_idx = {s: i for i, s in enumerate(REGIME_STATES)}
        include_micro = any(
            "toxicity_score" in w.packet.market_microstructure for w in train_windows[:10]
        )
        hist_X: list[list[float]] = [
            _extract_feature_vector(w.packet, include_micro=include_micro) for w in train_windows
        ]
        hist_ys: list[int] = [state_to_idx[w.ground_truth_state] for w in train_windows]
        hist_yt: list[int] = [1 if w.transition_realized else 0 for w in train_windows]

        glob_cnt: Counter[RegimeState] = Counter()
        sess_cnt: dict[str, Counter[RegimeState]] = {}
        sess_trans: dict[str, list[int]] = {}
        glob_trans = [0, 0]

        def _update_priors(w: CorpusWindowRecord) -> None:
            glob_cnt[w.ground_truth_state] += 1
            glob_trans[0] += 1 if w.transition_realized else 0
            glob_trans[1] += 1
            sess_cnt.setdefault(w.session_bucket, Counter())[w.ground_truth_state] += 1
            st = sess_trans.setdefault(w.session_bucket, [0, 0])
            st[0] += 1 if w.transition_realized else 0
            st[1] += 1

        for w in train_windows:
            _update_priors(w)

        def _get_prior(bucket: str) -> tuple[dict[RegimeState, float], float]:
            bc = sess_cnt.get(bucket)
            if bc and sum(bc.values()) >= 5:
                tot = sum(bc.values()) + 0.5 * len(REGIME_STATES)
                bt = sess_trans[bucket]
                return (
                    {s: (bc[s] + 0.5) / tot for s in REGIME_STATES},
                    (bt[0] + 0.5) / (bt[1] + 1.0),
                )
            tot = sum(glob_cnt.values()) + 0.5 * len(REGIME_STATES)
            return (
                {s: (glob_cnt[s] + 0.5) / tot for s in REGIME_STATES},
                (glob_trans[0] + 0.5) / (glob_trans[1] + 1.0),
            )

        horizon = test_windows[0].horizon if test_windows else "5m"
        embargo = HORIZON_EMBARGO_STEPS.get(horizon, 1)
        scaler, clf_s, clf_t = self._fit_models(
            np.asarray(hist_X, dtype=np.float64),
            np.asarray(hist_ys, dtype=np.int64),
            np.asarray(hist_yt, dtype=np.int64),
        )
        added_cursor = 0

        def _predict_single(
            pkt: MarketPacket,
            prior_probs: dict[RegimeState, float],
            prior_hazard: float,
        ) -> RegimeForecast:
            t0 = time.perf_counter()
            x_raw = np.asarray(
                [_extract_feature_vector(pkt, include_micro=include_micro)],
                dtype=np.float64,
            )
            x_sc = scaler.transform(x_raw)
            if clf_s is not None:
                raw_p = clf_s.predict_proba(x_sc)[0]
                classes = list(clf_s.classes_)
                lin_probs: dict[RegimeState, float] = {s: 1e-4 for s in REGIME_STATES}
                for cls_idx, prob_val in zip(classes, raw_p, strict=True):
                    lin_probs[REGIME_STATES[int(cls_idx)]] = max(1e-4, float(prob_val))
                tot_l = sum(lin_probs.values())
                lin_probs = {s: lin_probs[s] / tot_l for s in REGIME_STATES}
                probs_map = {s: 0.75 * lin_probs[s] + 0.25 * prior_probs[s] for s in REGIME_STATES}
                tot_m = sum(probs_map.values())
                probs = {s: probs_map[s] / tot_m for s in REGIME_STATES}
            else:
                probs = prior_probs

            if clf_t is not None:
                t_classes = list(clf_t.classes_)
                t_raw = clf_t.predict_proba(x_sc)[0]
                lin_haz = float(t_raw[t_classes.index(1)]) if 1 in t_classes else prior_hazard
                hazard = max(0.01, min(0.99, 0.70 * lin_haz + 0.30 * prior_hazard))
            else:
                hazard = max(0.01, min(0.99, prior_hazard))

            entropy = -sum(p * math.log(max(1e-9, p)) for p in probs.values()) / math.log(
                len(REGIME_STATES)
            )
            top_state = max(REGIME_STATES, key=lambda s: (probs[s], -REGIME_STATES.index(s)))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            rv_z = _fget(pkt, "cf_rv_z", "rv_z")
            sig1 = _safe_cite(pkt, "rv_z", "prev_settled_state")
            sig2 = _safe_cite(pkt, "ofi_proxy_z", "prev_settled_state")
            macro_flag = bool(_fget(pkt, "imminent_macro_4h", "session_macro_830"))

            return RegimeForecast(
                packet_id=pkt.packet_id,
                track_id=pkt.track_id,
                as_of_utc=pkt.as_of_utc,
                emitted_at_utc=pkt.as_of_utc + timedelta(seconds=1),
                system_version="baseline-intraday-ridge-v1",
                horizon=pkt.horizon,
                regime_state=top_state,
                state_probabilities=probs,
                transition_hazard=hazard,
                directional_tilt=max(
                    -1.0,
                    min(1.0, _fget(pkt, "past_window_ret_bps", "past_4h_ret_bps") / 150.0),
                ),
                epistemic_uncertainty=max(0.0, min(1.0, entropy)),
                semantic_factors=SemanticFactorVector(
                    macro_surprise_shock=max(-1.0, min(1.0, _fget(pkt, "cf_macro_shock_z") / 4.0)),
                    liquidity_stress=probs["STRESS_LIQUIDITY"],
                    catalyst_repricing_risk=1.0 if macro_flag else 0.2,
                    cross_asset_contagion=max(
                        0.0, min(1.0, _fget(pkt, "cf_sync", "sync", default=0.5))
                    ),
                    narrative_crowding=max(-1.0, min(1.0, _fget(pkt, "funding_z") / 4.0)),
                    catalyst_tag="macro_print" if macro_flag else "none",
                ),
                causal_rationale=(
                    f"[sig:{sig1}] Expanding L2 multinomial logistic regression anchored to session prior (rv_z={rv_z:.2f}).",
                    f"[sig:{sig2}] Sub-millisecond causal standardized feature linear projection.",
                ),
                skeptic_rebuttal="Linear L2 logistic models miss non-linear threshold interactions captured by tree ensembles.",
                telemetry=TelemetryRecord(latency_ms=round(elapsed_ms, 4)),
            )

        preds: dict[str, RegimeForecast] = {}
        for idx, w in enumerate(test_windows):
            settled_end = idx - embargo + 1
            while added_cursor < settled_end:
                sw = test_windows[added_cursor]
                hist_X.append(_extract_feature_vector(sw.packet, include_micro=include_micro))
                hist_ys.append(state_to_idx[sw.ground_truth_state])
                hist_yt.append(1 if sw.transition_realized else 0)
                _update_priors(sw)
                added_cursor += 1
            if idx > 0 and idx % self.refit_interval == 0:
                scaler, clf_s, clf_t = self._fit_models(
                    np.asarray(hist_X, dtype=np.float64),
                    np.asarray(hist_ys, dtype=np.int64),
                    np.asarray(hist_yt, dtype=np.int64),
                )
            p_pr, p_hz = _get_prior(w.session_bucket)
            preds[w.packet.packet_id] = _predict_single(w.packet, p_pr, p_hz)

        cf_preds: dict[str, RegimeForecast] = {}
        for pkt in cf_packets:
            b_str = str(pkt.structured_exogenous.get("session_bucket", ""))
            p_pr, p_hz = _get_prior(b_str)
            cf_preds[pkt.packet_id] = _predict_single(pkt, p_pr, p_hz)

        return preds, cf_preds
