"""Tests for causal taxonomy thresholds, Murphy decomposition, and calibration."""

from __future__ import annotations

import math

import pytest

from regimebench.calibration import compute_ece, cross_validated_calibration, fit_isotonic
from regimebench.scoring import (
    circular_block_bootstrap_diff,
    compute_binary_murphy,
    compute_multiclass_brier_report,
    compute_regime_index,
)
from regimebench.taxonomy import (
    ForwardPhysicsWindow,
    PhysicsSnapshot,
    assert_threshold_causality,
    label_regime_series,
)


def _make_series(n: int = 80) -> tuple[list[PhysicsSnapshot], list[ForwardPhysicsWindow]]:
    snaps: list[PhysicsSnapshot] = []
    fwds: list[ForwardPhysicsWindow] = []
    base_ts = 1_700_000_000_000
    for i in range(n):
        ts = base_ts + i * 4 * 3_600_000
        vol = 0.002 + 0.0007 * (i % 12)
        if i % 19 == 0:
            vol = 0.015
        is_mid_vol = 0.0045 <= vol <= 0.0085
        er = 0.88 if (i % 5 == 0 and is_mid_vol) else (0.15 + 0.04 * (i % 6))
        disp = 0.012 if (i % 11 == 0 and is_mid_vol) else (0.001 + 0.0005 * (i % 7))
        sync = 0.20 if (i % 11 == 0 and is_mid_vol) else (0.50 + 0.06 * (i % 7))
        snaps.append(
            PhysicsSnapshot(
                ts_ms=ts,
                realized_vol=vol,
                step_return_sigma=0.004,
                path_efficiency=er,
                dispersion=disp,
                sync=sync,
                usable=True,
            )
        )
        fwds.append(
            ForwardPhysicsWindow(
                ts_ms=ts,
                horizon_hours=4,
                fwd_realized_vol=vol,
                fwd_max_abs_return=0.003 + (0.016 if i % 19 == 0 else 0.0),
                fwd_path_efficiency=er,
                fwd_variance_ratio=1.25 if er > 0.6 else 0.85,
                fwd_dispersion=disp,
                fwd_sync=sync,
                fwd_range_bps=4.0 if i % 13 == 0 else 60.0,
                round_trip_cost_bps=4.0,
                forward_basket_return=0.005 if i % 2 == 0 else -0.004,
                usable=True,
            )
        )
    return snaps, fwds


def test_threshold_causality_and_murphy_identity() -> None:
    snaps, fwds = _make_series(85)
    assert_threshold_causality(snaps)
    labels = label_regime_series(snaps, fwds)
    assert len(labels) == 85
    ready = [lbl for lbl in labels if lbl.ready and lbl.state is not None]
    assert len(ready) >= 40
    assert {lbl.state for lbl in ready}.issuperset({"STRESS_LIQUIDITY", "TREND_ORDERLY"})

    probs = [0.8 if lbl.state == "STRESS_LIQUIDITY" else 0.15 for lbl in ready]
    ys = [1 if lbl.state == "STRESS_LIQUIDITY" else 0 for lbl in ready]
    m = compute_binary_murphy(probs, ys)
    reconstructed = m.reliability - m.resolution + m.uncertainty + m.within_bin_var
    assert math.isclose(m.brier, reconstructed, rel_tol=1e-9, abs_tol=1e-9)


def test_regime_index_bootstrap_and_calibration() -> None:
    assert compute_regime_index(0.0) == 50.0
    assert math.isclose(compute_regime_index(0.12), 62.0)
    assert compute_regime_index(1.5) == 100.0
    assert compute_regime_index(-2.0) == 0.0

    cand_losses = [0.20, 0.30, 0.25, 0.15, 0.22, 0.28, 0.19, 0.24, 0.21, 0.18]
    base_losses = [0.60, 0.55, 0.50, 0.65, 0.58, 0.52, 0.61, 0.57, 0.59, 0.62]
    ci = circular_block_bootstrap_diff(cand_losses, base_losses, block_len=3, n_boot=400, seed=7)
    assert ci.mean_diff > 0.3
    assert ci.ci_low > 0.2
    assert ci.p_value == 0.0

    p_raw = [0.95, 0.92, 0.90, 0.85, 0.20, 0.15, 0.10, 0.08, 0.88, 0.12]
    y_bin = [1, 1, 0, 1, 0, 0, 0, 1, 1, 0]
    ece = compute_ece(p_raw, y_bin)
    assert 0.0 <= ece.ece <= 1.0
    iso = fit_isotonic(p_raw, y_bin)
    preds = iso.predict([0.05, 0.5, 0.99])
    assert preds[0] <= preds[1] <= preds[2]
    cal = cross_validated_calibration(p_raw, y_bin, method="isotonic", n_folds=2)
    assert len(cal.calibrated_probs) == len(p_raw)

    # Multi-class brier report sanity
    probs_mc = [
        {
            "STRESS_LIQUIDITY": 0.7 if y == 1 else 0.05,
            "QUIET_ILLIQUID": 0.05 if y == 1 else 0.70,
            "DISPERSION_IDIO": 0.05,
            "TREND_ORDERLY": 0.10,
            "RANGE_ACTIVE": 0.10,
        }
        for y in y_bin
    ]
    outcomes_mc = ["STRESS_LIQUIDITY" if y == 1 else "QUIET_ILLIQUID" for y in y_bin]
    uniform = [
        {
            "STRESS_LIQUIDITY": 0.2,
            "QUIET_ILLIQUID": 0.2,
            "DISPERSION_IDIO": 0.2,
            "TREND_ORDERLY": 0.2,
            "RANGE_ACTIVE": 0.2,
        }
        for _ in y_bin
    ]
    rep = compute_multiclass_brier_report(
        probs_mc,
        outcomes_mc,  # type: ignore[arg-type]
        session_clim_probs=uniform,
        global_clim_probs=uniform,
        candidate_hazards=p_raw,
        transition_outcomes=[bool(y) for y in y_bin],
        epistemic_uncertainties=[0.2 for _ in y_bin],
    )
    assert rep.bss_vs_session_clim > 0.5
    with pytest.raises(ValueError):
        compute_binary_murphy([], [])
