"""Zero-parameter economic utility overlay bridging regime skill to risk control."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from regimebench.schemas import RegimeForecast, StrictModel, TrackId
from regimebench.taxonomy import HORIZON_TO_MINUTES, Horizon, RegimeState

DEFAULT_FEE_BPS: dict[TrackId, float] = {
    "crypto-24x7": 4.0,
    "tokenized-stocks": 6.0,
}


@dataclass(frozen=True, slots=True)
class EconomicWindowInput:
    """Realized return and pre-decision deterministic sleeve context for one window."""

    packet_id: str
    track_id: TrackId
    horizon: Horizon
    forward_basket_return: float
    past_4h_return: float
    ground_truth_state: RegimeState


class EconomicUtilityReport(StrictModel):
    """Fixed zero-parameter risk-governed vs unconditioned backtest comparison."""

    n_windows: int
    fee_bps: float
    strategy_sharpe: float
    unconditioned_sharpe: float
    sharpe_delta: float
    cumulative_return_pct: float
    unconditioned_return_pct: float
    max_drawdown_pct: float
    unconditioned_max_drawdown_pct: float
    drawdown_reduction_pct: float
    tail_loss_avoidance_pct: float
    avg_exposure: float


def _sharpe(returns: Sequence[float], *, steps_per_year: float) -> float:
    n = len(returns)
    if n < 2:
        return 0.0
    mean_r = sum(returns) / n
    var_r = sum((r - mean_r) ** 2 for r in returns) / (n - 1)
    sd = math.sqrt(max(0.0, var_r))
    if sd <= 1e-12:
        return 0.0
    return (mean_r / sd) * math.sqrt(steps_per_year)


def _max_drawdown_pct(returns: Sequence[float]) -> float:
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in returns:
        equity *= max(0.05, 1.0 + r)
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        max_dd = max(max_dd, dd)
    return max_dd * 100.0


def _cum_return_pct(returns: Sequence[float]) -> float:
    equity = 1.0
    for r in returns:
        equity *= max(0.05, 1.0 + r)
    return (equity - 1.0) * 100.0


def compute_economic_utility(
    forecasts: Sequence[RegimeForecast],
    windows: Sequence[EconomicWindowInput],
    *,
    fee_bps: float | None = None,
) -> EconomicUtilityReport:
    """Simulate fixed regime-conditioned risk scaling & sleeve switching with zero free params."""
    if not forecasts or len(forecasts) != len(windows):
        raise ValueError("forecasts and windows must be non-empty and identical length")

    track_id = windows[0].track_id
    eff_fee_bps = DEFAULT_FEE_BPS.get(track_id, 5.0) if fee_bps is None else fee_bps
    fee_rate = eff_fee_bps / 10_000.0
    horizon = windows[0].horizon
    steps_per_year = (365.0 * 24.0 * 60.0) / float(HORIZON_TO_MINUTES[horizon])

    strat_rets: list[float] = []
    uncond_rets: list[float] = []
    exposures: list[float] = []
    stress_avoided_losses: list[float] = []

    prev_pos = 0.0
    prev_uncond_pos = 0.0

    for fc, win in zip(forecasts, windows, strict=True):
        probs = fc.state_probabilities
        exposure = max(
            0.0, min(1.0, 1.0 - probs["STRESS_LIQUIDITY"] - 0.5 * probs["QUIET_ILLIQUID"])
        )
        exposures.append(exposure)

        mom_dir = 1.0 if win.past_4h_return >= 0.0 else -1.0
        mr_dir = -mom_dir
        trend_denom = probs["TREND_ORDERLY"] + probs["RANGE_ACTIVE"]
        trend_w = (probs["TREND_ORDERLY"] / trend_denom) if trend_denom > 1e-9 else 0.5
        sleeve_signal = trend_w * mom_dir + (1.0 - trend_w) * mr_dir

        pos = exposure * sleeve_signal
        uncond_pos = mom_dir

        turnover = abs(pos - prev_pos)
        uncond_turnover = abs(uncond_pos - prev_uncond_pos)
        prev_pos = pos
        prev_uncond_pos = uncond_pos

        strat_r = pos * win.forward_basket_return - turnover * fee_rate
        uncond_r = uncond_pos * win.forward_basket_return - uncond_turnover * fee_rate
        strat_rets.append(strat_r)
        uncond_rets.append(uncond_r)

        if win.ground_truth_state == "STRESS_LIQUIDITY":
            # Measure loss reduction relative to unconditioned magnitude during stress windows
            uncond_loss = abs(min(0.0, uncond_r))
            strat_loss = abs(min(0.0, strat_r))
            if uncond_loss > 1e-9:
                stress_avoided_losses.append((uncond_loss - strat_loss) / uncond_loss)

    strat_dd = _max_drawdown_pct(strat_rets)
    uncond_dd = _max_drawdown_pct(uncond_rets)
    dd_reduction = ((uncond_dd - strat_dd) / uncond_dd) * 100.0 if uncond_dd > 1e-9 else 0.0
    tail_avoid = (
        (sum(stress_avoided_losses) / len(stress_avoided_losses)) * 100.0
        if stress_avoided_losses
        else 0.0
    )
    strat_sharpe = _sharpe(strat_rets, steps_per_year=steps_per_year)
    uncond_sharpe = _sharpe(uncond_rets, steps_per_year=steps_per_year)

    return EconomicUtilityReport(
        n_windows=len(windows),
        fee_bps=eff_fee_bps,
        strategy_sharpe=strat_sharpe,
        unconditioned_sharpe=uncond_sharpe,
        sharpe_delta=strat_sharpe - uncond_sharpe,
        cumulative_return_pct=_cum_return_pct(strat_rets),
        unconditioned_return_pct=_cum_return_pct(uncond_rets),
        max_drawdown_pct=strat_dd,
        unconditioned_max_drawdown_pct=uncond_dd,
        drawdown_reduction_pct=dd_reduction,
        tail_loss_avoidance_pct=tail_avoid,
        avg_exposure=sum(exposures) / len(exposures),
    )
