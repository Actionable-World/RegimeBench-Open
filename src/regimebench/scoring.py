"""Probabilistic scoring, Murphy decomposition, Regime Index, and 5-axis diagnostics."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

from regimebench.calibration import CalibrationComparison, ECEReport, validate_binary_inputs
from regimebench.counterfactuals import CounterfactualAuditResult
from regimebench.schemas import Horizon, StrictModel, TrackId
from regimebench.taxonomy import REGIME_STATES, RegimeState, linear_quantile


class MurphyDecomposition(StrictModel):
    """Exact 10-bin Murphy decomposition of binary Brier score."""

    brier: float
    reliability: float
    resolution: float
    uncertainty: float
    within_bin_var: float
    bss_vs_base: float
    n_samples: int


class BootstrapCI(StrictModel):
    """Circular block-bootstrap paired performance comparison."""

    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    n_boot: int
    block_len: int


class MultiClassBrierReport(StrictModel):
    """Unified multi-class Brier, per-state Murphy, and epistemic honesty diagnostics."""

    n_samples: int
    multiclass_brier: float
    session_clim_brier: float
    bss_vs_session_clim: float
    global_clim_brier: float
    bss_vs_global_clim: float
    per_state_murphy: dict[RegimeState, MurphyDecomposition]
    transition_murphy: MurphyDecomposition | None
    stress_murphy: MurphyDecomposition
    uncertainty_error_spearman: float | None


class DiagnosticAxes(StrictModel):
    """5-axis 0-100 diagnostic profile for visual radar and balanced comparison."""

    skill: float
    calibration: float
    stress_transition: float
    causal_robustness: float
    epistemic_honesty: float


class SliceScorecard(StrictModel):
    """Complete verified scorecard for one `(track_id, horizon)` slice."""

    track_id: TrackId
    horizon: Horizon
    corpus_sha256: str
    n_windows: int
    regime_index: float
    axes: DiagnosticAxes
    brier_report: MultiClassBrierReport
    bootstrap_vs_session_clim: BootstrapCI
    ece_top1: ECEReport
    post_cal_comparison: CalibrationComparison
    gate_a_pass_rate: float
    counterfactual_audit: CounterfactualAuditResult | None = None


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def compute_regime_index(bss_vs_session_clim: float) -> float:
    """Convert Brier Skill Score vs session climatology to 0-100 Regime Index (50 = clim)."""
    if not math.isfinite(bss_vs_session_clim):
        return 0.0
    return _clamp(50.0 + 100.0 * bss_vs_session_clim, 0.0, 100.0)


def compute_diagnostic_axes(
    *,
    brier_report: MultiClassBrierReport,
    ece_top1: ECEReport,
    counterfactual_audit: CounterfactualAuditResult | None,
) -> DiagnosticAxes:
    """Compute the 5 standardized 0-100 diagnostic radar axes."""
    skill = compute_regime_index(brier_report.bss_vs_session_clim)
    calibration = _clamp(100.0 * (1.0 - ece_top1.ece / 0.15), 0.0, 100.0)
    trans_bss = (
        brier_report.transition_murphy.bss_vs_base
        if brier_report.transition_murphy is not None
        else 0.0
    )
    stress_trans = _clamp(
        50.0 + 100.0 * 0.5 * (brier_report.stress_murphy.bss_vs_base + trans_bss),
        0.0,
        100.0,
    )
    causal_robustness = (
        _clamp(100.0 * counterfactual_audit.pass_rate, 0.0, 100.0)
        if counterfactual_audit is not None
        else 50.0
    )
    epistemic_honesty = (
        _clamp(50.0 + 50.0 * brier_report.uncertainty_error_spearman, 0.0, 100.0)
        if brier_report.uncertainty_error_spearman is not None
        else 50.0
    )
    return DiagnosticAxes(
        skill=skill,
        calibration=calibration,
        stress_transition=stress_trans,
        causal_robustness=causal_robustness,
        epistemic_honesty=epistemic_honesty,
    )


def compute_binary_murphy(
    probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    n_bins: int = 10,
) -> MurphyDecomposition:
    """Compute Brier score and exact finite-bin Murphy decomposition."""
    validate_binary_inputs(probs, outcomes, n_bins=n_bins)
    n = len(probs)
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    brier_sum = 0.0
    outcome_sum = 0.0

    for p, y in zip(probs, outcomes, strict=True):
        yf = float(y)
        brier_sum += (p - yf) ** 2
        outcome_sum += yf
        idx = min(n_bins - 1, int(p * n_bins))
        buckets[idx].append((p, yf))

    brier = brier_sum / n
    o_bar = outcome_sum / n
    uncertainty = o_bar * (1.0 - o_bar)
    reliability = 0.0
    resolution = 0.0
    within_bin_var = 0.0

    for bucket in buckets:
        nk = len(bucket)
        if nk == 0:
            continue
        p_bar_k = sum(p for p, _ in bucket) / nk
        o_bar_k = sum(y for _, y in bucket) / nk
        weight = nk / n
        reliability += weight * ((p_bar_k - o_bar_k) ** 2)
        resolution += weight * ((o_bar_k - o_bar) ** 2)
        within_bin_var += sum((p - p_bar_k) * (p + p_bar_k - 2.0 * y) for p, y in bucket) / n

    bss_vs_base = 1.0 - (brier / uncertainty) if uncertainty > 1e-12 else 0.0
    return MurphyDecomposition(
        brier=brier,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        within_bin_var=within_bin_var,
        bss_vs_base=bss_vs_base,
        n_samples=n,
    )


def multiclass_brier_losses(
    probs_list: Sequence[Mapping[RegimeState, float]],
    outcomes: Sequence[RegimeState],
) -> tuple[float, ...]:
    """Compute per-sample 5-state Brier loss `sum_c (p_ic - I(y_i == c))^2`."""
    if not probs_list:
        raise ValueError("probs_list cannot be empty")
    if len(probs_list) != len(outcomes):
        raise ValueError("probs_list and outcomes length mismatch")
    losses: list[float] = []
    for probs, outcome in zip(probs_list, outcomes, strict=True):
        if set(probs.keys()) != set(REGIME_STATES):
            raise ValueError(f"state_probabilities must define exactly {REGIME_STATES}")
        if outcome not in REGIME_STATES:
            raise ValueError(f"invalid regime state outcome {outcome!r}")
        loss = 0.0
        for state in REGIME_STATES:
            p = probs[state]
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                raise ValueError(f"invalid probability for {state}: {p!r}")
            target = 1.0 if state == outcome else 0.0
            loss += (p - target) ** 2
        losses.append(loss)
    return tuple(losses)


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute sample Pearson correlation, returning 0.0 for constant or length < 2 vectors."""
    if len(xs) != len(ys):
        raise ValueError("pearson_correlation inputs must have identical length")
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for x, y in zip(xs, ys, strict=True):
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("pearson_correlation values must be finite")
        dx = x - mx
        dy = y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    denom = math.sqrt(sxx * syy)
    if denom <= 1e-15:
        return 0.0
    return max(-1.0, min(1.0, sxy / denom))


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman_rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute Spearman rank correlation with average ties; None if length < 3 or constant."""
    if len(xs) != len(ys):
        raise ValueError("spearman_rank_correlation inputs must have identical length")
    if len(xs) < 3:
        return None
    for x, y in zip(xs, ys, strict=True):
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("spearman_rank_correlation values must be finite")
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    if len(set(rx)) <= 1 or len(set(ry)) <= 1:
        return None
    return pearson_correlation(rx, ry)


def circular_block_bootstrap_diff(
    candidate_losses: Sequence[float],
    baseline_losses: Sequence[float],
    *,
    block_len: int = 6,
    n_boot: int = 1000,
    seed: int = 42,
) -> BootstrapCI:
    """Compute circular block-bootstrap CI for `baseline_loss - candidate_loss` (> 0 = better)."""
    if not candidate_losses:
        raise ValueError("candidate_losses cannot be empty")
    if len(candidate_losses) != len(baseline_losses):
        raise ValueError("candidate_losses and baseline_losses length mismatch")
    if block_len < 1:
        raise ValueError("block_len must be >= 1")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")

    diffs = [b - c for c, b in zip(candidate_losses, baseline_losses, strict=True)]
    for d in diffs:
        if not math.isfinite(d):
            raise ValueError("losses must be finite")
    n = len(diffs)
    mean_diff = sum(diffs) / n
    eff_block = max(1, min(block_len, n))
    n_blocks = math.ceil(n / eff_block)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        total = 0.0
        taken = 0
        for _ in range(n_blocks):
            start = rng.randrange(n)
            for offset in range(eff_block):
                if taken >= n:
                    break
                total += diffs[(start + offset) % n]
                taken += 1
        boot_means.append(total / n)

    p_value = sum(1 for m in boot_means if m <= 0.0) / n_boot
    ci_low = linear_quantile(boot_means, 0.025)
    ci_high = linear_quantile(boot_means, 0.975)
    return BootstrapCI(
        mean_diff=mean_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        n_boot=n_boot,
        block_len=eff_block,
    )


def compute_multiclass_brier_report(
    candidate_probs: Sequence[Mapping[RegimeState, float]],
    outcomes: Sequence[RegimeState],
    *,
    session_clim_probs: Sequence[Mapping[RegimeState, float]],
    global_clim_probs: Sequence[Mapping[RegimeState, float]],
    candidate_hazards: Sequence[float] | None = None,
    transition_outcomes: Sequence[bool] | None = None,
    epistemic_uncertainties: Sequence[float] | None = None,
    n_bins: int = 10,
) -> MultiClassBrierReport:
    """Compute unified multi-class Brier skill and per-state Murphy diagnostics."""
    cand_losses = multiclass_brier_losses(candidate_probs, outcomes)
    sess_losses = multiclass_brier_losses(session_clim_probs, outcomes)
    glob_losses = multiclass_brier_losses(global_clim_probs, outcomes)

    n = len(cand_losses)
    cand_brier = sum(cand_losses) / n
    sess_brier = sum(sess_losses) / n
    glob_brier = sum(glob_losses) / n

    bss_sess = 1.0 - (cand_brier / sess_brier) if sess_brier > 1e-12 else 0.0
    bss_glob = 1.0 - (cand_brier / glob_brier) if glob_brier > 1e-12 else 0.0

    per_state: dict[RegimeState, MurphyDecomposition] = {}
    for state in REGIME_STATES:
        state_probs = [p[state] for p in candidate_probs]
        state_y = [1 if y == state else 0 for y in outcomes]
        per_state[state] = compute_binary_murphy(state_probs, state_y, n_bins=n_bins)

    transition_murphy: MurphyDecomposition | None = None
    if candidate_hazards is not None and transition_outcomes is not None:
        if len(candidate_hazards) != n or len(transition_outcomes) != n:
            raise ValueError("hazard and transition_outcomes lengths must match outcomes")
        trans_y = [1 if t else 0 for t in transition_outcomes]
        transition_murphy = compute_binary_murphy(candidate_hazards, trans_y, n_bins=n_bins)

    uncertainty_corr: float | None = None
    if epistemic_uncertainties is not None:
        if len(epistemic_uncertainties) != n:
            raise ValueError("epistemic_uncertainties length must match outcomes")
        uncertainty_corr = spearman_rank_correlation(epistemic_uncertainties, cand_losses)

    return MultiClassBrierReport(
        n_samples=n,
        multiclass_brier=cand_brier,
        session_clim_brier=sess_brier,
        bss_vs_session_clim=bss_sess,
        global_clim_brier=glob_brier,
        bss_vs_global_clim=bss_glob,
        per_state_murphy=per_state,
        transition_murphy=transition_murphy,
        stress_murphy=per_state["STRESS_LIQUIDITY"],
        uncertainty_error_spearman=uncertainty_corr,
    )
