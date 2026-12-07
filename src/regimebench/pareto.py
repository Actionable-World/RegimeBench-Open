"""Cost, token, and latency Pareto frontier computation."""

from __future__ import annotations

from collections.abc import Sequence

from regimebench.schemas import RegimeForecast, StrictModel
from regimebench.taxonomy import linear_quantile


class ParetoStats(StrictModel):
    """Aggregated cost and runtime telemetry across a benchmark evaluation."""

    n_forecasts: int
    total_prompt_tokens: int
    total_completion_tokens: int
    avg_prompt_tokens: float
    avg_completion_tokens: float
    total_cost_usd: float
    cost_per_1k_usd: float
    p50_latency_ms: float
    p95_latency_ms: float


def compute_pareto_stats(forecasts: Sequence[RegimeForecast]) -> ParetoStats:
    """Summarize cost, token footprint, and latency quantiles across forecasts."""
    if not forecasts:
        return ParetoStats(
            n_forecasts=0,
            total_prompt_tokens=0,
            total_completion_tokens=0,
            avg_prompt_tokens=0.0,
            avg_completion_tokens=0.0,
            total_cost_usd=0.0,
            cost_per_1k_usd=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
        )

    n = len(forecasts)
    p_tok = sum(fc.telemetry.prompt_tokens for fc in forecasts)
    c_tok = sum(fc.telemetry.completion_tokens for fc in forecasts)
    cost = sum(fc.telemetry.cost_usd for fc in forecasts)
    latencies = [fc.telemetry.latency_ms for fc in forecasts]

    return ParetoStats(
        n_forecasts=n,
        total_prompt_tokens=p_tok,
        total_completion_tokens=c_tok,
        avg_prompt_tokens=p_tok / n,
        avg_completion_tokens=c_tok / n,
        total_cost_usd=cost,
        cost_per_1k_usd=(cost / n) * 1000.0,
        p50_latency_ms=linear_quantile(latencies, 0.50),
        p95_latency_ms=linear_quantile(latencies, 0.95),
    )


def mark_pareto_frontier(
    points: Sequence[tuple[str, float, float, float]],
) -> set[str]:
    """Return IDs non-dominated in `(score_up, cost_down, latency_down)`.

    Each input tuple is `(entry_id, regime_index, cost_per_1k_usd, p50_latency_ms)`.
    An entry A dominates B if A is at least as good on all 3 objectives and strictly
    better on at least one.
    """
    non_dominated: set[str] = set()
    for id_b, s_b, c_b, l_b in points:
        dominated = False
        for id_a, s_a, c_a, l_a in points:
            if id_a == id_b:
                continue
            no_worse = (s_a >= s_b - 1e-9) and (c_a <= c_b + 1e-9) and (l_a <= l_b + 1e-9)
            strictly_better = (s_a > s_b + 1e-6) or (c_a < c_b - 1e-6) or (l_a < l_b - 1e-6)
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            non_dominated.add(id_b)
    return non_dominated
