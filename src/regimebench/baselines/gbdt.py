"""Walk-forward HistGradientBoosting / LightGBM baseline (`Non-LLM Algorithm`)."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from datetime import timedelta
from typing import Any, Literal

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from regimebench.corpus import CorpusWindowRecord
from regimebench.schemas import (
    MarketPacket,
    RegimeForecast,
    SemanticFactorVector,
    TelemetryRecord,
)
from regimebench.taxonomy import HORIZON_EMBARGO_STEPS, REGIME_STATES, RegimeState

SESSION_BUCKETS: tuple[str, ...] = (
    "asia_session",
    "europe_session",
    "us_hours",
    "late_us_crossover",
    "us_rth",
    "us_premarket_830",
    "us_afterhours",
    "us_overnight",
    "weekend_closed",
)


def _num(pkt: MarketPacket, *keys: str, default: float = 0.0) -> float:
    for k in keys:
        for mapping in (pkt.structured_exogenous, pkt.market_microstructure):
            if k in mapping:
                v = mapping[k]
                if isinstance(v, bool):
                    return 1.0 if v else 0.0
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    return float(v)
    return default


def _extract_feature_vector(pkt: MarketPacket, *, include_micro: bool = False) -> list[float]:
    """Extract fixed leak-free numeric feature vector supporting CF overrides cleanly."""
    micro = pkt.market_microstructure
    exo = pkt.structured_exogenous

    rv_z = _num(pkt, "cf_rv_z", "rv_z")
    rv_ratio = _num(pkt, "rv_ratio_short_long", default=1.0)
    step_vol_bps = _num(pkt, "step_vol_bps", default=30.0)
    max_ret_sigma = _num(pkt, "cf_novelty_z", "max_ret_sigma", default=1.0)
    path_eff = _num(pkt, "cf_er", "path_efficiency", default=0.35)
    er_4h = _num(pkt, "cf_er", "er_4h", default=0.40)
    er_24h = _num(pkt, "er_24h", default=0.30)
    disp_z = _num(pkt, "cf_disp_z", "disp_z")
    sync = _num(pkt, "cf_sync", "sync", default=0.50)
    rng_cost = _num(pkt, "cf_range_cost_ratio", "range_cost_ratio", default=4.0)
    past_4h_ret = _num(pkt, "past_4h_ret_bps")
    past_24h_ret = _num(pkt, "past_24h_ret_bps")
    cs_spread = _num(pkt, "cs_spread_bps")
    vol_ratio = _num(pkt, "volume_ratio", default=1.0)
    event_jump = _num(pkt, "cf_event_jump", "event_jump")
    dwell = _num(pkt, "prev_state_dwell", default=1.0)
    fund_mean = _num(pkt, "funding_mean_bps")
    fund_z = _num(pkt, "funding_z")

    dvol_1 = _num(pkt, "dvol_c1_z")
    dvol_1_chg = _num(pkt, "dvol_c1_24h_chg")
    dvol_2 = _num(pkt, "dvol_c2_z")
    iv_rv = _num(pkt, "iv_rv_ratio", default=1.0)

    sess_rth = _num(pkt, "session_rth")
    sess_wknd = _num(pkt, "session_weekend")
    sess_830 = _num(pkt, "session_macro_830")
    hrs_open = _num(pkt, "hours_to_us_open")
    hrs_macro = _num(pkt, "hours_to_macro_event", default=168.0)
    imm_4h = _num(pkt, "imminent_macro_4h")
    imm_24h = _num(pkt, "imminent_macro_24h")
    macro_shock_z = _num(pkt, "cf_macro_shock_z")
    liq_stress = _num(pkt, "cf_liquidity_stress")

    # Apply extreme shock proxies onto base feature slots when counterfactual overrides appear
    eff_rv_z = max(rv_z, macro_shock_z) if macro_shock_z > 0.0 else rv_z
    if liq_stress > 0.0:
        eff_rv_z = max(eff_rv_z, 3.0 * liq_stress)

    prev_state = str(micro.get("prev_settled_state", "RANGE_ACTIVE"))
    prev_oh = [1.0 if prev_state == s else 0.0 for s in REGIME_STATES]

    sess_bucket = str(exo.get("session_bucket", ""))
    sess_oh = [1.0 if sess_bucket == b else 0.0 for b in SESSION_BUCKETS]

    base_vec = [
        eff_rv_z,
        rv_ratio,
        step_vol_bps,
        max_ret_sigma,
        path_eff,
        er_4h,
        er_24h,
        disp_z,
        sync,
        rng_cost,
        past_4h_ret,
        past_24h_ret,
        cs_spread,
        vol_ratio,
        event_jump,
        dwell,
        fund_mean,
        fund_z,
        dvol_1,
        dvol_1_chg,
        dvol_2,
        iv_rv,
        sess_rth,
        sess_wknd,
        sess_830,
        hrs_open,
        hrs_macro,
        imm_4h,
        imm_24h,
        *prev_oh,
        *sess_oh,
    ]
    if not include_micro:
        return base_vec

    ofi_proxy_z = _num(pkt, "ofi_proxy_z")
    parkinson_ratio = _num(pkt, "parkinson_vol_ratio", default=1.0)
    amihud_z = _num(pkt, "amihud_illiq_z")
    micro_jump = _num(pkt, "micro_jump_rate")
    spread_proxy = _num(pkt, "spread_proxy_bps", default=1.5)
    tox = _num(pkt, "toxicity_score")
    if liq_stress > 0.0:
        tox = max(tox, min(1.0, liq_stress))
    return [
        *base_vec,
        ofi_proxy_z,
        parkinson_ratio,
        amihud_z,
        micro_jump,
        spread_proxy,
        tox,
    ]


class WalkForwardGBDTBaseline:
    """Strictly causal expanding-window gradient-boosted decision trees baseline."""

    baseline_id = "walkforward-gbdt"
    method_type = "non_llm_algorithm"

    def __init__(
        self,
        *,
        backend: Literal["sklearn", "lightgbm"] = "sklearn",
        refit_interval: int = 40,
        random_state: int = 42,
    ) -> None:
        self.backend = backend
        self.refit_interval = refit_interval
        self.random_state = random_state
        self.name = (
            "Walk-Forward LightGBM" if backend == "lightgbm" else "Walk-Forward GBDT (HistGBM)"
        )

    def _fit_classifiers(
        self,
        X: np.ndarray[Any, Any],
        y_state: np.ndarray[Any, Any],
        y_trans: np.ndarray[Any, Any],
    ) -> tuple[Any, Any]:
        if self.backend == "lightgbm":
            import lightgbm as lgb

            clf_s = lgb.LGBMClassifier(
                n_estimators=120,
                max_depth=4,
                learning_rate=0.05,
                subsample_for_bin=500,
                min_child_samples=12,
                random_state=self.random_state,
                verbose=-1,
            )
            clf_t = lgb.LGBMClassifier(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.05,
                min_child_samples=12,
                random_state=self.random_state,
                verbose=-1,
            )
        else:
            clf_s = HistGradientBoostingClassifier(
                max_iter=50,
                max_depth=2,
                learning_rate=0.04,
                min_samples_leaf=45,
                l2_regularization=12.0,
                random_state=self.random_state,
            )
            clf_t = HistGradientBoostingClassifier(
                max_iter=50,
                max_depth=2,
                learning_rate=0.04,
                min_samples_leaf=45,
                l2_regularization=12.0,
                random_state=self.random_state,
            )
        clf_s.fit(X, y_state)
        if len(set(y_trans.tolist())) >= 2:
            clf_t.fit(X, y_trans)
        else:
            clf_t = None
        return clf_s, clf_t

    def _predict_single(
        self,
        clf_s: Any,
        clf_t: Any,
        pkt: MarketPacket,
        latency_ms: float,
        prior_probs: dict[RegimeState, float] | None = None,
        prior_hazard: float = 0.35,
        include_micro: bool = False,
    ) -> RegimeForecast:
        x = np.asarray(
            [_extract_feature_vector(pkt, include_micro=include_micro)], dtype=np.float64
        )
        raw_p = clf_s.predict_proba(x)[0]
        classes = list(clf_s.classes_)
        tree_probs: dict[RegimeState, float] = {s: 1e-4 for s in REGIME_STATES}
        for cls_idx, prob_val in zip(classes, raw_p, strict=True):
            state_name = REGIME_STATES[int(cls_idx)]
            tree_probs[state_name] = max(1e-4, float(prob_val))
        tot_t = sum(tree_probs.values())
        tree_probs = {s: tree_probs[s] / tot_t for s in REGIME_STATES}

        if prior_probs is not None:
            # Conservative causal shrinkage reduces multi-class variance under noisy 24h overlap
            alpha = 0.65 if pkt.horizon == "4h" else 0.50
            probs_map = {
                s: alpha * tree_probs[s] + (1.0 - alpha) * prior_probs[s] for s in REGIME_STATES
            }
            tot = sum(probs_map.values())
            probs = {s: probs_map[s] / tot for s in REGIME_STATES}
        else:
            probs = tree_probs

        if clf_t is not None:
            t_classes = list(clf_t.classes_)
            t_raw = clf_t.predict_proba(x)[0]
            tree_haz = float(t_raw[t_classes.index(1)]) if 1 in t_classes else prior_hazard
            hazard = 0.65 * tree_haz + 0.35 * prior_hazard
        else:
            hazard = prior_hazard
        hazard = max(0.01, min(0.99, hazard))

        entropy = -sum(p * math.log(max(1e-9, p)) for p in probs.values()) / math.log(
            len(REGIME_STATES)
        )
        top_state = max(REGIME_STATES, key=lambda s: (probs[s], -REGIME_STATES.index(s)))
        rv_z = _num(pkt, "cf_rv_z", "rv_z")
        disp_z = _num(pkt, "cf_disp_z", "disp_z")
        macro_flag = bool(_num(pkt, "imminent_macro_4h", "session_macro_830"))

        return RegimeForecast(
            packet_id=pkt.packet_id,
            track_id=pkt.track_id,
            as_of_utc=pkt.as_of_utc,
            emitted_at_utc=pkt.as_of_utc + timedelta(seconds=1),
            system_version=f"baseline-walkforward-{self.backend}-v1",
            horizon=pkt.horizon,
            regime_state=top_state,
            state_probabilities=probs,
            transition_hazard=hazard,
            directional_tilt=max(-1.0, min(1.0, _num(pkt, "past_4h_ret_bps") / 250.0)),
            epistemic_uncertainty=max(0.0, min(1.0, entropy)),
            semantic_factors=SemanticFactorVector(
                macro_surprise_shock=max(-1.0, min(1.0, _num(pkt, "cf_macro_shock_z") / 4.0)),
                liquidity_stress=probs["STRESS_LIQUIDITY"],
                catalyst_repricing_risk=1.0 if macro_flag else 0.15,
                cross_asset_contagion=_num(pkt, "cf_sync", "sync", default=0.5),
                narrative_crowding=max(-1.0, min(1.0, _num(pkt, "funding_z") / 4.0)),
                catalyst_tag="macro_print" if macro_flag else "none",
            ),
            causal_rationale=(
                f"[sig:rv_z] Walk-forward {self.backend} GBDT conditional probabilities (rv_z={rv_z:.2f}, disp_z={disp_z:.2f}).",
                "[sig:prev_settled_state] Strictly past-only expanding window with horizon-matched embargo.",
            ),
            skeptic_rebuttal="Tabular tree ensembles generalize well on recurring regimes but can struggle with unprecedented semantic catalysts.",
            telemetry=TelemetryRecord(latency_ms=round(latency_ms, 4)),
        )

    def fit_and_predict(
        self,
        train_windows: Sequence[CorpusWindowRecord],
        test_windows: Sequence[CorpusWindowRecord],
        cf_packets: Sequence[MarketPacket] = (),
    ) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
        """Run expanding walk-forward GBDT with horizon-matched embargo."""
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

        def _get_prior(pkt: MarketPacket, bucket: str) -> tuple[dict[RegimeState, float], float]:
            del pkt
            bc = sess_cnt.get(bucket)
            if bc and sum(bc.values()) >= 5:
                tot = sum(bc.values()) + 0.5 * len(REGIME_STATES)
                probs = {s: (bc[s] + 0.5) / tot for s in REGIME_STATES}
                bt = sess_trans[bucket]
                haz = (bt[0] + 0.5) / (bt[1] + 1.0)
                return probs, haz
            tot = sum(glob_cnt.values()) + 0.5 * len(REGIME_STATES)
            probs = {s: (glob_cnt[s] + 0.5) / tot for s in REGIME_STATES}
            haz = (glob_trans[0] + 0.5) / (glob_trans[1] + 1.0)
            return probs, haz

        horizon = test_windows[0].horizon if test_windows else "4h"
        embargo = HORIZON_EMBARGO_STEPS.get(horizon, 1)

        clf_s, clf_t = self._fit_classifiers(
            np.asarray(hist_X, dtype=np.float64),
            np.asarray(hist_ys, dtype=np.int64),
            np.asarray(hist_yt, dtype=np.int64),
        )
        added_cursor = 0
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
                clf_s, clf_t = self._fit_classifiers(
                    np.asarray(hist_X, dtype=np.float64),
                    np.asarray(hist_ys, dtype=np.int64),
                    np.asarray(hist_yt, dtype=np.int64),
                )

            p_pr, p_hz = _get_prior(w.packet, w.session_bucket)
            t0 = time.perf_counter()
            fc = self._predict_single(
                clf_s,
                clf_t,
                w.packet,
                (time.perf_counter() - t0) * 1000.0,
                prior_probs=p_pr,
                prior_hazard=p_hz,
                include_micro=include_micro,
            )
            preds[w.packet.packet_id] = fc

        cf_preds: dict[str, RegimeForecast] = {}
        for pkt in cf_packets:
            b_str = str(pkt.structured_exogenous.get("session_bucket", ""))
            p_pr, p_hz = _get_prior(pkt, b_str)
            t0 = time.perf_counter()
            cf_preds[pkt.packet_id] = self._predict_single(
                clf_s,
                clf_t,
                pkt,
                (time.perf_counter() - t0) * 1000.0,
                prior_probs=p_pr,
                prior_hazard=p_hz,
                include_micro=include_micro,
            )
        return preds, cf_preds
