"""Unified Regime Taxonomy v2 (`regime-tax-v2`) and deterministic forward-physics labeler."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

TAXONOMY_VERSION: Literal["regime-tax-v2"] = "regime-tax-v2"

Horizon = Literal["4h", "24h"]
HORIZONS: tuple[Horizon, ...] = ("4h", "24h")
HORIZON_TO_HOURS: dict[Horizon, int] = {"4h": 4, "24h": 24}

RegimeState = Literal[
    "STRESS_LIQUIDITY",
    "QUIET_ILLIQUID",
    "DISPERSION_IDIO",
    "TREND_ORDERLY",
    "RANGE_ACTIVE",
]
REGIME_STATES: tuple[RegimeState, ...] = (
    "STRESS_LIQUIDITY",
    "QUIET_ILLIQUID",
    "DISPERSION_IDIO",
    "TREND_ORDERLY",
    "RANGE_ACTIVE",
)

STATE_DESCRIPTIONS: dict[RegimeState, str] = {
    "STRESS_LIQUIDITY": "Volatility surge, tail-return jump (>= 3 sigma), or liquidity dislocation.",
    "QUIET_ILLIQUID": "Compressed volatility or sub-cost movement where round-trip costs dominate range.",
    "DISPERSION_IDIO": "High cross-asset dispersion paired with low cross-sectional synchronization.",
    "TREND_ORDERLY": "High path efficiency with persistent variance ratio (> 1.0) under normal vol.",
    "RANGE_ACTIVE": "Active two-way trading range without tail stress or clean directional persistence.",
}


@dataclass(frozen=True, slots=True)
class HourlyBar:
    """Single OHLCV 1-hour bar for one market instrument."""

    ts_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True, slots=True)
class TaxonomyThresholds:
    """Past-only quantile parameters defining `regime-tax-v2` state boundaries."""

    trailing_window: int = 180
    min_samples: int = 30
    stress_vol_quantile: float = 0.85
    quiet_vol_quantile: float = 0.40
    stress_abs_ret_sigma: float = 3.0
    dispersion_high_quantile: float = 0.75
    sync_low_quantile: float = 0.35
    trend_er_high_quantile: float = 0.67
    trend_vr_min: float = 1.0
    min_move_cost_multiple: float = 2.0

    def __post_init__(self) -> None:
        if self.trailing_window < 2:
            raise ValueError("trailing_window must be >= 2")
        if self.min_samples < 2 or self.min_samples > self.trailing_window:
            raise ValueError("min_samples must satisfy 2 <= min_samples <= trailing_window")
        quantiles = (
            ("stress_vol_quantile", self.stress_vol_quantile),
            ("quiet_vol_quantile", self.quiet_vol_quantile),
            ("dispersion_high_quantile", self.dispersion_high_quantile),
            ("sync_low_quantile", self.sync_low_quantile),
            ("trend_er_high_quantile", self.trend_er_high_quantile),
        )
        for name, q in quantiles:
            if not math.isfinite(q) or not (0.0 < q < 1.0):
                raise ValueError(f"{name} must lie strictly inside (0, 1)")
        if self.quiet_vol_quantile >= self.stress_vol_quantile:
            raise ValueError("quiet_vol_quantile must be strictly below stress_vol_quantile")
        if not math.isfinite(self.stress_abs_ret_sigma) or self.stress_abs_ret_sigma <= 0.0:
            raise ValueError("stress_abs_ret_sigma must be finite and > 0")
        if not math.isfinite(self.trend_vr_min) or self.trend_vr_min <= 0.0:
            raise ValueError("trend_vr_min must be finite and > 0")
        if not math.isfinite(self.min_move_cost_multiple) or self.min_move_cost_multiple < 0.0:
            raise ValueError("min_move_cost_multiple must be finite and >= 0")


@dataclass(frozen=True, slots=True)
class PhysicsSnapshot:
    """Past-known structural physics features available at decision timestamp `ts_ms`."""

    ts_ms: int
    realized_vol: float
    step_return_sigma: float
    path_efficiency: float
    dispersion: float
    sync: float
    usable: bool = True

    def is_valid(self) -> bool:
        return (
            self.usable
            and math.isfinite(self.realized_vol)
            and self.realized_vol >= 0.0
            and math.isfinite(self.step_return_sigma)
            and self.step_return_sigma > 0.0
            and math.isfinite(self.path_efficiency)
            and 0.0 <= self.path_efficiency <= 1.0
            and math.isfinite(self.dispersion)
            and self.dispersion >= 0.0
            and math.isfinite(self.sync)
            and 0.0 <= self.sync <= 1.0
        )


@dataclass(frozen=True, slots=True)
class ForwardPhysicsWindow:
    """Realized market physics over forward horizon `(ts_ms, ts_ms + horizon]`."""

    ts_ms: int
    horizon_hours: int
    fwd_realized_vol: float
    fwd_max_abs_return: float
    fwd_path_efficiency: float
    fwd_variance_ratio: float
    fwd_dispersion: float
    fwd_sync: float
    fwd_range_bps: float
    round_trip_cost_bps: float
    liquidity_shock: bool = False
    forward_basket_return: float = 0.0
    usable: bool = True

    def is_valid(self) -> bool:
        return (
            self.usable
            and self.horizon_hours > 0
            and math.isfinite(self.fwd_realized_vol)
            and self.fwd_realized_vol >= 0.0
            and math.isfinite(self.fwd_max_abs_return)
            and self.fwd_max_abs_return >= 0.0
            and math.isfinite(self.fwd_path_efficiency)
            and 0.0 <= self.fwd_path_efficiency <= 1.0
            and math.isfinite(self.fwd_variance_ratio)
            and self.fwd_variance_ratio >= 0.0
            and math.isfinite(self.fwd_dispersion)
            and self.fwd_dispersion >= 0.0
            and math.isfinite(self.fwd_sync)
            and 0.0 <= self.fwd_sync <= 1.0
            and math.isfinite(self.fwd_range_bps)
            and self.fwd_range_bps >= 0.0
            and math.isfinite(self.round_trip_cost_bps)
            and self.round_trip_cost_bps >= 0.0
            and math.isfinite(self.forward_basket_return)
        )


@dataclass(frozen=True, slots=True)
class CausalThresholdPoint:
    """Causal trailing quantile thresholds computed strictly from observations `<= ts_ms`."""

    ts_ms: int
    ready: bool
    q_vol_stress: float | None
    q_vol_quiet: float | None
    q_disp_high: float | None
    q_sync_low: float | None
    q_er_high: float | None
    step_return_sigma: float | None


@dataclass(frozen=True, slots=True)
class GroundTruthLabel:
    """Deterministic `regime-tax-v2` outcome label for one forward horizon window."""

    ts_ms: int
    horizon_hours: int
    ready: bool
    state: RegimeState | None
    transition_realized: bool | None
    tail_shock_realized: bool | None
    reason: str


def linear_quantile(values: Sequence[float], q: float) -> float:
    """Compute a deterministic linear-interpolated quantile over finite values."""
    if not values:
        raise ValueError("linear_quantile requires at least one value")
    if not math.isfinite(q) or not (0.0 <= q <= 1.0):
        raise ValueError("quantile q must lie in [0, 1]")
    for v in values:
        if not math.isfinite(v):
            raise ValueError("linear_quantile values must be finite")
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _window_metrics(
    asset_returns: Sequence[Sequence[float]],
    asset_ranges_bps: Sequence[Sequence[float]],
) -> tuple[float, float, float, float, float, float, float, float]:
    """Compute window `(vol, max_abs_ret, path_eff, vr, disp, sync, range_bps, basket_ret)`."""
    n_assets = len(asset_returns)
    horizon_steps = len(asset_returns[0])
    basket_rets: list[float] = []
    disps: list[float] = []
    syncs: list[float] = []

    for h in range(horizon_steps):
        cross = [asset_returns[a][h] for a in range(n_assets)]
        mean_r = sum(cross) / n_assets
        basket_rets.append(mean_r)
        if n_assets >= 2:
            var_cs = sum((r - mean_r) ** 2 for r in cross) / n_assets
            disps.append(math.sqrt(max(0.0, var_cs)))
            pos_count = sum(1 for r in cross if r > 1e-12)
            neg_count = sum(1 for r in cross if r < -1e-12)
            active = pos_count + neg_count
            if active == 0:
                syncs.append(0.5)
            else:
                syncs.append(max(pos_count, neg_count) / n_assets)
        else:
            disps.append(0.0)
            syncs.append(1.0)

    realized_vol = math.sqrt(sum(r * r for r in basket_rets) / horizon_steps)
    max_abs_ret = max((abs(r) for r in basket_rets), default=0.0)
    net_ret = sum(basket_rets)
    sum_abs = sum(abs(r) for r in basket_rets)
    path_eff = min(1.0, max(0.0, abs(net_ret) / sum_abs)) if sum_abs > 1e-12 else 0.0

    # Variance ratio using non-overlapping or overlapping k-step vs 1-step variance
    var_1 = sum(r * r for r in basket_rets) / horizon_steps
    if var_1 > 1e-15 and horizon_steps >= 2:
        k = min(4, horizon_steps)
        k_sums = [sum(basket_rets[i : i + k]) for i in range(0, horizon_steps - k + 1)]
        var_k = sum(x * x for x in k_sums) / (len(k_sums) * k)
        vr = max(0.0, var_k / var_1)
    else:
        vr = 0.0

    disp_mean = sum(disps) / len(disps)
    sync_mean = sum(syncs) / len(syncs)
    mean_range_bps = sum(sum(asset_ranges_bps[a]) / horizon_steps for a in range(n_assets)) / max(
        1, n_assets
    )
    return (
        realized_vol,
        max_abs_ret,
        path_eff,
        vr,
        disp_mean,
        sync_mean,
        max(0.0, mean_range_bps),
        net_ret,
    )


def compute_physics_from_bars(
    aligned_bars: Mapping[str, Sequence[HourlyBar]],
    *,
    bar_index: int,
    horizon_hours: int,
    round_trip_cost_bps: float,
    sigma_lookback_hours: int = 168,
) -> tuple[PhysicsSnapshot, ForwardPhysicsWindow] | None:
    """Compute past `PhysicsSnapshot` and forward `ForwardPhysicsWindow` at `bar_index`.

    Decision timestamp `ts_ms` is the close of `aligned_bars[sym][bar_index]`.
    Past metrics use bars `(bar_index - horizon_hours, ..., bar_index]`.
    Forward metrics use bars `(bar_index + 1, ..., bar_index + horizon_hours]`.
    Returns `None` if insufficient past or forward bars exist.
    """
    if not aligned_bars:
        return None
    symbols = sorted(aligned_bars.keys())
    total_bars = len(aligned_bars[symbols[0]])
    for sym in symbols:
        if len(aligned_bars[sym]) != total_bars:
            raise ValueError(f"aligned_bars length mismatch for symbol {sym!r}")

    min_needed = max(horizon_hours + 1, 25)
    if bar_index < min_needed or bar_index + horizon_hours >= total_bars:
        return None

    anchor_bar = aligned_bars[symbols[0]][bar_index]
    ts_ms = anchor_bar.ts_ms

    past_returns: list[list[float]] = []
    past_ranges: list[list[float]] = []
    fwd_returns: list[list[float]] = []
    fwd_ranges: list[list[float]] = []
    sigma_series_basket: list[float] = []

    sigma_start = max(1, bar_index - sigma_lookback_hours + 1)
    n_sigma = bar_index - sigma_start + 1
    basket_hist = [0.0] * n_sigma

    for sym in symbols:
        bars = aligned_bars[sym]
        p_rets: list[float] = []
        p_rngs: list[float] = []
        for idx in range(bar_index - horizon_hours + 1, bar_index + 1):
            prev_c = bars[idx - 1].close
            cur = bars[idx]
            if prev_c <= 0.0 or cur.close <= 0.0 or cur.low <= 0.0:
                return None
            p_rets.append(math.log(cur.close / prev_c))
            p_rngs.append(((cur.high - cur.low) / cur.close) * 10_000.0)
        past_returns.append(p_rets)
        past_ranges.append(p_rngs)

        f_rets: list[float] = []
        f_rngs: list[float] = []
        for idx in range(bar_index + 1, bar_index + horizon_hours + 1):
            prev_c = bars[idx - 1].close
            cur = bars[idx]
            if prev_c <= 0.0 or cur.close <= 0.0 or cur.low <= 0.0:
                return None
            f_rets.append(math.log(cur.close / prev_c))
            f_rngs.append(((cur.high - cur.low) / cur.close) * 10_000.0)
        fwd_returns.append(f_rets)
        fwd_ranges.append(f_rngs)

        for offset, idx in enumerate(range(sigma_start, bar_index + 1)):
            prev_c = bars[idx - 1].close
            cur_c = bars[idx].close
            if prev_c > 0.0 and cur_c > 0.0:
                basket_hist[offset] += math.log(cur_c / prev_c) / len(symbols)

    sigma_series_basket = basket_hist
    if len(sigma_series_basket) >= 2:
        mean_s = sum(sigma_series_basket) / len(sigma_series_basket)
        var_s = sum((x - mean_s) ** 2 for x in sigma_series_basket) / len(sigma_series_basket)
        step_sigma = max(1e-4, math.sqrt(max(0.0, var_s)))
    else:
        step_sigma = 1e-3

    p_vol, _, p_er, _, p_disp, p_sync, _, _ = _window_metrics(past_returns, past_ranges)
    f_vol, f_max_ret, f_er, f_vr, f_disp, f_sync, f_rng, f_ret = _window_metrics(
        fwd_returns, fwd_ranges
    )

    # Multi-step path range in bps based on cumulative extreme excursion over forward window
    cum = 0.0
    min_cum = 0.0
    max_cum = 0.0
    n_assets = len(fwd_returns)
    for h in range(horizon_hours):
        cum += sum(fwd_returns[a][h] for a in range(n_assets)) / n_assets
        min_cum = min(min_cum, cum)
        max_cum = max(max_cum, cum)
    cum_range_bps = max(f_rng, (max_cum - min_cum) * 10_000.0)

    snap = PhysicsSnapshot(
        ts_ms=ts_ms,
        realized_vol=p_vol,
        step_return_sigma=step_sigma,
        path_efficiency=p_er,
        dispersion=p_disp,
        sync=p_sync,
        usable=True,
    )
    fwd = ForwardPhysicsWindow(
        ts_ms=ts_ms,
        horizon_hours=horizon_hours,
        fwd_realized_vol=f_vol,
        fwd_max_abs_return=f_max_ret,
        fwd_path_efficiency=f_er,
        fwd_variance_ratio=f_vr,
        fwd_dispersion=f_disp,
        fwd_sync=f_sync,
        fwd_range_bps=cum_range_bps,
        round_trip_cost_bps=round_trip_cost_bps,
        liquidity_shock=False,
        forward_basket_return=f_ret,
        usable=True,
    )
    return snap, fwd


def compute_causal_thresholds(
    snapshots: Sequence[PhysicsSnapshot],
    cfg: TaxonomyThresholds | None = None,
) -> tuple[CausalThresholdPoint, ...]:
    """Compute rolling past-only thresholds at each timestamp `t` using only bars `<= t`."""
    tcfg = cfg if cfg is not None else TaxonomyThresholds()
    out: list[CausalThresholdPoint] = []
    prev_ts: int | None = None

    for idx, snap in enumerate(snapshots):
        if prev_ts is not None and snap.ts_ms <= prev_ts:
            raise ValueError(
                f"snapshots must have strictly increasing ts_ms ({snap.ts_ms} <= {prev_ts})"
            )
        prev_ts = snap.ts_ms

        if not snap.is_valid():
            out.append(
                CausalThresholdPoint(
                    ts_ms=snap.ts_ms,
                    ready=False,
                    q_vol_stress=None,
                    q_vol_quiet=None,
                    q_disp_high=None,
                    q_sync_low=None,
                    q_er_high=None,
                    step_return_sigma=None,
                )
            )
            continue

        start = max(0, idx - tcfg.trailing_window + 1)
        window = [item for item in snapshots[start : idx + 1] if item.is_valid()]
        if len(window) < tcfg.min_samples:
            out.append(
                CausalThresholdPoint(
                    ts_ms=snap.ts_ms,
                    ready=False,
                    q_vol_stress=None,
                    q_vol_quiet=None,
                    q_disp_high=None,
                    q_sync_low=None,
                    q_er_high=None,
                    step_return_sigma=None,
                )
            )
            continue

        vols = [item.realized_vol for item in window]
        disps = [item.dispersion for item in window]
        syncs = [item.sync for item in window]
        ers = [item.path_efficiency for item in window]

        out.append(
            CausalThresholdPoint(
                ts_ms=snap.ts_ms,
                ready=True,
                q_vol_stress=linear_quantile(vols, tcfg.stress_vol_quantile),
                q_vol_quiet=linear_quantile(vols, tcfg.quiet_vol_quantile),
                q_disp_high=linear_quantile(disps, tcfg.dispersion_high_quantile),
                q_sync_low=linear_quantile(syncs, tcfg.sync_low_quantile),
                q_er_high=linear_quantile(ers, tcfg.trend_er_high_quantile),
                step_return_sigma=snap.step_return_sigma,
            )
        )

    return tuple(out)


def _float_opt_close(a: float | None, b: float | None, *, atol: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=atol)


def assert_threshold_causality(
    snapshots: Sequence[PhysicsSnapshot],
    cfg: TaxonomyThresholds | None = None,
    *,
    sample_cutoffs: Sequence[int] | None = None,
    atol: float = 1e-12,
) -> None:
    """Verify prefix truncation `snapshots[:k+1]` matches full evaluation at indices `<= k`."""
    n = len(snapshots)
    if n == 0:
        return

    full = compute_causal_thresholds(snapshots, cfg)
    raw_cutoffs = (
        [0, min(5, n - 1), n // 4, n // 2, (3 * n) // 4, n - 1]
        if sample_cutoffs is None
        else sample_cutoffs
    )
    cutoffs = sorted({idx for idx in raw_cutoffs if 0 <= idx < n})

    for cutoff in cutoffs:
        prefix = compute_causal_thresholds(snapshots[: cutoff + 1], cfg)
        if len(prefix) != cutoff + 1:
            raise ValueError(f"prefix length mismatch at cutoff {cutoff}")
        for idx in range(cutoff + 1):
            a = full[idx]
            b = prefix[idx]
            if a.ts_ms != b.ts_ms or a.ready != b.ready:
                raise ValueError(f"causality mismatch at index {idx} for cutoff {cutoff}")
            fields = (
                (a.q_vol_stress, b.q_vol_stress),
                (a.q_vol_quiet, b.q_vol_quiet),
                (a.q_disp_high, b.q_disp_high),
                (a.q_sync_low, b.q_sync_low),
                (a.q_er_high, b.q_er_high),
                (a.step_return_sigma, b.step_return_sigma),
            )
            if any(not _float_opt_close(x, y, atol=atol) for x, y in fields):
                raise ValueError(f"numeric lookahead detected at index {idx} for cutoff {cutoff}")


def label_forward_regime(
    threshold: CausalThresholdPoint,
    fwd: ForwardPhysicsWindow,
    cfg: TaxonomyThresholds | None = None,
) -> GroundTruthLabel:
    """Classify a single forward horizon window using strict mutually exclusive precedence."""
    if threshold.ts_ms != fwd.ts_ms:
        raise ValueError(
            f"timestamp mismatch between threshold ({threshold.ts_ms}) and forward ({fwd.ts_ms})"
        )
    if not threshold.ready:
        return GroundTruthLabel(
            ts_ms=fwd.ts_ms,
            horizon_hours=fwd.horizon_hours,
            ready=False,
            state=None,
            transition_realized=None,
            tail_shock_realized=None,
            reason="thresholds_not_ready",
        )
    if not fwd.is_valid():
        return GroundTruthLabel(
            ts_ms=fwd.ts_ms,
            horizon_hours=fwd.horizon_hours,
            ready=False,
            state=None,
            transition_realized=None,
            tail_shock_realized=None,
            reason="unusable_forward_window",
        )

    assert threshold.q_vol_stress is not None
    assert threshold.q_vol_quiet is not None
    assert threshold.q_disp_high is not None
    assert threshold.q_sync_low is not None
    assert threshold.q_er_high is not None
    assert threshold.step_return_sigma is not None

    tcfg = cfg if cfg is not None else TaxonomyThresholds()

    if (
        fwd.liquidity_shock
        or fwd.fwd_realized_vol >= threshold.q_vol_stress
        or fwd.fwd_max_abs_return >= tcfg.stress_abs_ret_sigma * threshold.step_return_sigma
    ):
        state: RegimeState = "STRESS_LIQUIDITY"
        reason = "stress_vol_tail_or_liquidity_shock"
    elif (
        fwd.fwd_realized_vol < threshold.q_vol_quiet
        or fwd.fwd_range_bps < tcfg.min_move_cost_multiple * fwd.round_trip_cost_bps
    ):
        state = "QUIET_ILLIQUID"
        reason = "quiet_vol_or_subcost_range"
    elif fwd.fwd_dispersion >= threshold.q_disp_high and fwd.fwd_sync <= threshold.q_sync_low:
        state = "DISPERSION_IDIO"
        reason = "high_dispersion_low_sync"
    elif (
        fwd.fwd_path_efficiency >= threshold.q_er_high
        and fwd.fwd_variance_ratio > tcfg.trend_vr_min
    ):
        state = "TREND_ORDERLY"
        reason = "high_efficiency_persistent_trend"
    else:
        state = "RANGE_ACTIVE"
        reason = "active_non_trend_non_stress_range"

    return GroundTruthLabel(
        ts_ms=fwd.ts_ms,
        horizon_hours=fwd.horizon_hours,
        ready=True,
        state=state,
        transition_realized=None,
        tail_shock_realized=(state == "STRESS_LIQUIDITY"),
        reason=reason,
    )


def label_regime_series(
    snapshots: Sequence[PhysicsSnapshot],
    forward_windows: Sequence[ForwardPhysicsWindow],
    cfg: TaxonomyThresholds | None = None,
) -> tuple[GroundTruthLabel, ...]:
    """Label an entire aligned series including `transition_realized` across ready bars."""
    if len(snapshots) != len(forward_windows):
        raise ValueError(
            f"snapshots ({len(snapshots)}) and forward_windows ({len(forward_windows)}) "
            "length mismatch"
        )
    thresholds = compute_causal_thresholds(snapshots, cfg)
    out: list[GroundTruthLabel] = []
    prev_ready_state: RegimeState | None = None

    for thresh, fwd in zip(thresholds, forward_windows, strict=True):
        raw = label_forward_regime(thresh, fwd, cfg)
        if not raw.ready or raw.state is None:
            out.append(raw)
            continue
        transition = None if prev_ready_state is None else (raw.state != prev_ready_state)
        prev_ready_state = raw.state
        out.append(
            GroundTruthLabel(
                ts_ms=raw.ts_ms,
                horizon_hours=raw.horizon_hours,
                ready=True,
                state=raw.state,
                transition_realized=transition,
                tail_shock_realized=raw.tail_shock_realized,
                reason=raw.reason,
            )
        )

    return tuple(out)
