"""Expected Calibration Error (ECE), Platt scaling, and PAVA isotonic post-calibration."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from regimebench.schemas import StrictModel


def validate_binary_inputs(
    probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    n_bins: int,
) -> None:
    """Validate binary probability forecasts and {0, 1} realized outcomes."""
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    if not probs:
        raise ValueError("probs cannot be empty")
    if len(probs) != len(outcomes):
        raise ValueError("probs and outcomes length mismatch")
    for p, y in zip(probs, outcomes, strict=True):
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"probability must lie in [0, 1]: {p!r}")
        if y not in (0, 1):
            raise ValueError(f"binary outcome must be 0 or 1: {y!r}")


class CalibrationBin(StrictModel):
    """One reliability bin inside a 10-bin ECE evaluation."""

    bin_index: int
    lower: float
    upper: float
    count: int
    mean_pred: float
    empirical_rate: float
    abs_gap: float


class ECEReport(StrictModel):
    """Expected Calibration Error (`ECE`) and Maximum Calibration Error (`MaxCE`)."""

    ece: float
    max_ce: float
    n_samples: int
    bins: tuple[CalibrationBin, ...]


class CalibrationComparison(StrictModel):
    """Pre- vs post-calibration ECE and Brier scores under out-of-fold validation."""

    method: Literal["platt", "isotonic"]
    raw_ece: float
    calibrated_ece: float
    raw_brier: float
    calibrated_brier: float
    calibrated_probs: tuple[float, ...]


def compute_ece(
    probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    n_bins: int = 10,
) -> ECEReport:
    """Compute equal-width Expected Calibration Error (`ECE`) across `n_bins`."""
    validate_binary_inputs(probs, outcomes, n_bins=n_bins)
    n = len(probs)
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, outcomes, strict=True):
        idx = min(n_bins - 1, int(p * n_bins))
        buckets[idx].append((p, float(y)))

    bins_out: list[CalibrationBin] = []
    ece = 0.0
    max_ce = 0.0
    for idx, bucket in enumerate(buckets):
        lower = idx / n_bins
        upper = (idx + 1) / n_bins
        count = len(bucket)
        if count == 0:
            bins_out.append(
                CalibrationBin(
                    bin_index=idx,
                    lower=lower,
                    upper=upper,
                    count=0,
                    mean_pred=0.0,
                    empirical_rate=0.0,
                    abs_gap=0.0,
                )
            )
            continue
        mean_pred = sum(p for p, _ in bucket) / count
        emp_rate = sum(y for _, y in bucket) / count
        gap = abs(mean_pred - emp_rate)
        ece += (count / n) * gap
        max_ce = max(max_ce, gap)
        bins_out.append(
            CalibrationBin(
                bin_index=idx,
                lower=lower,
                upper=upper,
                count=count,
                mean_pred=mean_pred,
                empirical_rate=emp_rate,
                abs_gap=gap,
            )
        )

    return ECEReport(ece=ece, max_ce=max_ce, n_samples=n, bins=tuple(bins_out))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _logit(p: float) -> float:
    clipped = min(1.0 - 1e-6, max(1e-6, p))
    return math.log(clipped / (1.0 - clipped))


@dataclass(frozen=True, slots=True)
class PlattCalibrator:
    """Logistic Platt calibrator over log-odds `sigmoid(coef * logit(p) + intercept)`."""

    coef: float
    intercept: float

    def predict(self, probs: Sequence[float]) -> tuple[float, ...]:
        return tuple(_sigmoid(self.coef * _logit(p) + self.intercept) for p in probs)


def fit_platt(
    probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    l2: float = 1e-2,
    max_iter: int = 50,
) -> PlattCalibrator:
    """Fit an L2-regularized Platt scaling model via Newton-Raphson."""
    validate_binary_inputs(probs, outcomes, n_bins=2)
    if not math.isfinite(l2) or l2 <= 0.0:
        raise ValueError("l2 must be finite and > 0")
    xs = [_logit(p) for p in probs]
    ys = [float(y) for y in outcomes]

    coef = 1.0
    intercept = 0.0
    for _ in range(max_iter):
        g0 = l2 * intercept
        g1 = l2 * (coef - 1.0)
        h00 = l2
        h01 = 0.0
        h11 = l2
        for x, y in zip(xs, ys, strict=True):
            q = _sigmoid(coef * x + intercept)
            w = max(1e-9, q * (1.0 - q))
            err = q - y
            g0 += err
            g1 += err * x
            h00 += w
            h01 += w * x
            h11 += w * x * x
        det = h00 * h11 - h01 * h01
        if abs(det) <= 1e-15:
            break
        d_int = -(h11 * g0 - h01 * g1) / det
        d_coef = -(-h01 * g0 + h00 * g1) / det
        intercept += d_int
        coef += d_coef
        if max(abs(d_int), abs(d_coef)) < 1e-8:
            break

    return PlattCalibrator(coef=coef, intercept=intercept)


@dataclass(frozen=True, slots=True)
class IsotonicCalibrator:
    """Monotonic non-decreasing piecewise-constant Pool-Adjacent-Violators calibrator."""

    upper_bounds: tuple[float, ...]
    values: tuple[float, ...]

    def predict(self, probs: Sequence[float]) -> tuple[float, ...]:
        if not self.upper_bounds:
            raise ValueError("calibrator has no fitted blocks")
        out: list[float] = []
        for p in probs:
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                raise ValueError(f"probability must lie in [0, 1]: {p!r}")
            idx = bisect_left(self.upper_bounds, p)
            if idx >= len(self.values):
                idx = len(self.values) - 1
            out.append(self.values[idx])
        return tuple(out)


def fit_isotonic(probs: Sequence[float], outcomes: Sequence[int]) -> IsotonicCalibrator:
    """Fit a monotonic isotonic regressor using exact Pool-Adjacent-Violators (PAVA)."""
    validate_binary_inputs(probs, outcomes, n_bins=2)
    paired = sorted(zip(probs, outcomes, strict=True), key=lambda pair: pair[0])

    blocks: list[list[float]] = []
    for p, y in paired:
        if blocks and blocks[-1][0] == p:
            blocks[-1][1] += float(y)
            blocks[-1][2] += 1.0
        else:
            blocks.append([p, float(y), 1.0])

    pooled: list[list[float]] = []
    for blk in blocks:
        pooled.append(blk)
        while len(pooled) >= 2:
            prev = pooled[-2]
            curr = pooled[-1]
            if (prev[1] / prev[2]) <= (curr[1] / curr[2]):
                break
            prev[0] = curr[0]
            prev[1] += curr[1]
            prev[2] += curr[2]
            pooled.pop()

    bounds = tuple(blk[0] for blk in pooled)
    values = tuple(min(1.0, max(0.0, blk[1] / blk[2])) for blk in pooled)
    return IsotonicCalibrator(upper_bounds=bounds, values=values)


def _mean_brier(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    return sum((p - float(y)) ** 2 for p, y in zip(probs, outcomes, strict=True)) / len(probs)


def cross_validated_calibration(
    probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    method: Literal["platt", "isotonic"] = "isotonic",
    n_folds: int = 5,
    n_bins: int = 10,
) -> CalibrationComparison:
    """Evaluate out-of-fold post-hoc calibration over contiguous chronological folds."""
    validate_binary_inputs(probs, outcomes, n_bins=n_bins)
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    n = len(probs)
    eff_folds = min(n_folds, n)

    raw_ece_report = compute_ece(probs, outcomes, n_bins=n_bins)
    raw_brier = _mean_brier(probs, outcomes)

    calibrated: list[float] = list(probs)
    if n >= eff_folds * 2:
        fold_sizes = [n // eff_folds + (1 if i < n % eff_folds else 0) for i in range(eff_folds)]
        cursor = 0
        for size in fold_sizes:
            val_idx = range(cursor, cursor + size)
            train_probs = [probs[i] for i in range(n) if i not in val_idx]
            train_y = [outcomes[i] for i in range(n) if i not in val_idx]
            val_probs = [probs[i] for i in val_idx]

            if len(set(train_y)) < 2:
                preds = tuple(val_probs)
            elif method == "platt":
                preds = fit_platt(train_probs, train_y).predict(val_probs)
            else:
                preds = fit_isotonic(train_probs, train_y).predict(val_probs)

            for idx, pred_val in zip(val_idx, preds, strict=True):
                calibrated[idx] = pred_val
            cursor += size

    cal_ece_report = compute_ece(calibrated, outcomes, n_bins=n_bins)
    cal_brier = _mean_brier(calibrated, outcomes)
    return CalibrationComparison(
        method=method,
        raw_ece=raw_ece_report.ece,
        calibrated_ece=cal_ece_report.ece,
        raw_brier=raw_brier,
        calibrated_brier=cal_brier,
        calibrated_probs=tuple(calibrated),
    )
