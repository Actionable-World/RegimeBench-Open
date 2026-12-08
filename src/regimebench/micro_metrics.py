"""Dedicated execution & safety metrics for `RegimeBench-Micro` (`5m`, `30m`, `1h`)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from regimebench.corpus import CorpusWindowRecord
from regimebench.schemas import Horizon, RegimeForecast, StrictModel, TrackId
from regimebench.taxonomy import HORIZON_PROFILES, linear_quantile


class MicroExecutionReport(StrictModel):
    """Sub-hour execution readiness, latency SLA, churn & quote protection diagnostics."""

    track_id: TrackId
    horizon: Horizon
    n_windows: int
    latency_sla_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    latency_sla_pass_rate: float
    meets_latency_sla: bool
    stress_early_warning_recall: float
    stress_false_alarm_rate: float
    stress_f1: float
    predicted_churn_rate: float
    realized_churn_rate: float
    churn_ratio: float
    quote_protection_bps: float
    micro_readiness_score: float


def compute_micro_execution_report(
    forecasts: Sequence[RegimeForecast],
    windows: Sequence[CorpusWindowRecord],
    *,
    regime_index: float,
) -> MicroExecutionReport:
    """Compute intraday/microstructure execution diagnostics for one slice."""
    if not forecasts or len(forecasts) != len(windows):
        raise ValueError("forecasts and windows must be non-empty and identical length")

    track_id = windows[0].track_id
    horizon = windows[0].horizon
    n = len(windows)
    latency_sla = HORIZON_PROFILES[horizon].latency_sla_p95_ms

    latencies = [float(fc.telemetry.latency_ms) for fc in forecasts]
    p50_ms = linear_quantile(latencies, 0.50)
    p95_ms = linear_quantile(latencies, 0.95)
    sla_pass_rate = sum(1 for lat in latencies if lat <= latency_sla) / n
    meets_sla = p95_ms <= latency_sla

    tp_warn = 0
    fn_warn = 0
    fp_alarm = 0
    tn_alarm = 0
    quote_edge_bps = 0.0

    for fc, win in zip(forecasts, windows, strict=True):
        p_stress = fc.state_probabilities["STRESS_LIQUIDITY"]
        warned = p_stress >= 0.30 or fc.transition_hazard >= 0.55
        alarm = p_stress >= 0.45
        is_stress = win.ground_truth_state == "STRESS_LIQUIDITY"

        if is_stress:
            if warned:
                tp_warn += 1
            else:
                fn_warn += 1
        else:
            if alarm:
                fp_alarm += 1
            else:
                tn_alarm += 1

        raw_spread = win.packet.market_microstructure.get("spread_proxy_bps", 1.5)
        spread_bps = (
            float(raw_spread)
            if isinstance(raw_spread, (int, float))
            and not isinstance(raw_spread, bool)
            and math.isfinite(float(raw_spread))
            else 1.5
        )
        fwd_abs_bps = abs(win.forward_basket_return) * 10_000.0
        if is_stress:
            quote_edge_bps += p_stress * fwd_abs_bps
        else:
            quote_edge_bps -= p_stress * 0.5 * spread_bps

    total_stress = tp_warn + fn_warn
    total_non_stress = fp_alarm + tn_alarm
    stress_recall = (tp_warn / total_stress) if total_stress > 0 else 1.0
    stress_far = (fp_alarm / total_non_stress) if total_non_stress > 0 else 0.0

    if tp_warn > 0:
        precision = tp_warn / max(1, tp_warn + fp_alarm)
        stress_f1 = (2.0 * precision * stress_recall) / max(1e-9, precision + stress_recall)
    else:
        stress_f1 = 0.0

    if n > 1:
        pred_switches = sum(
            1 for i in range(1, n) if forecasts[i].regime_state != forecasts[i - 1].regime_state
        )
        real_switches = sum(
            1
            for i in range(1, n)
            if windows[i].ground_truth_state != windows[i - 1].ground_truth_state
        )
        pred_churn = pred_switches / (n - 1)
        real_churn = real_switches / (n - 1)
    else:
        pred_churn = 0.0
        real_churn = 0.0

    if real_churn > 1e-6:
        churn_ratio = pred_churn / real_churn
    elif pred_churn == 0.0:
        churn_ratio = 1.0
    else:
        churn_ratio = 2.0

    readiness = max(
        0.0,
        min(
            100.0,
            0.40 * regime_index
            + 0.25 * (100.0 * sla_pass_rate)
            + 0.20 * (100.0 * stress_recall)
            + 0.15 * max(0.0, 100.0 * (1.0 - stress_far)),
        ),
    )

    return MicroExecutionReport(
        track_id=track_id,
        horizon=horizon,
        n_windows=n,
        latency_sla_ms=latency_sla,
        p50_latency_ms=p50_ms,
        p95_latency_ms=p95_ms,
        latency_sla_pass_rate=sla_pass_rate,
        meets_latency_sla=meets_sla,
        stress_early_warning_recall=stress_recall,
        stress_false_alarm_rate=stress_far,
        stress_f1=stress_f1,
        predicted_churn_rate=pred_churn,
        realized_churn_rate=real_churn,
        churn_ratio=churn_ratio,
        quote_protection_bps=quote_edge_bps,
        micro_readiness_score=readiness,
    )
