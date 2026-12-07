"""Causal counterfactual perturbation suite (`RegimeBench-CF`) and monotonicity evaluator."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Literal

from regimebench.deidentify import audit_no_leakage
from regimebench.schemas import (
    MarketPacket,
    RegimeForecast,
    ScalarValue,
    SignalItem,
    StrictModel,
)
from regimebench.taxonomy import RegimeState

PerturbationKind = Literal[
    "vol_stress_spike",
    "quiet_compression",
    "dispersion_decoupling",
    "trend_persistence_surge",
    "macro_shock_stress",
]
PERTURBATION_KINDS: tuple[PerturbationKind, ...] = (
    "vol_stress_spike",
    "quiet_compression",
    "dispersion_decoupling",
    "trend_persistence_surge",
    "macro_shock_stress",
)


class PerturbationCase(StrictModel):
    """One paired counterfactual perturbation derived from a frozen signal packet."""

    case_id: str
    base_packet_id: str
    kind: PerturbationKind
    perturbed_packet: MarketPacket
    expected_increased_states: tuple[RegimeState, ...]
    expected_hazard_direction: Literal["increase", "decrease", "any"]
    description: str


class CounterfactualAuditResult(StrictModel):
    """Aggregate pass rate and per-kind breakdown of counterfactual sensitivity."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    min_pass_rate: float
    meets_threshold: bool
    per_kind_pass_rate: dict[PerturbationKind, float]
    failed_case_ids: tuple[str, ...]


def _apply_perturbation_overrides(
    packet: MarketPacket,
    kind: PerturbationKind,
) -> tuple[dict[str, ScalarValue], dict[str, ScalarValue], tuple[SignalItem, ...]]:
    micro = dict(packet.market_microstructure)
    exo = dict(packet.structured_exogenous)
    events = list(packet.semantic_events)

    def _set_matching(tokens: tuple[str, ...], val: ScalarValue) -> None:
        for k in list(micro):
            low = k.lower()
            if any(tok in low for tok in tokens):
                micro[k] = val
        for k in list(exo):
            low = k.lower()
            if any(tok in low for tok in tokens):
                exo[k] = val

    def _set_cf(key: str, val: ScalarValue) -> None:
        micro.pop(key, None)
        exo[key] = val

    if kind == "vol_stress_spike":
        _set_matching(("rv_z", "vol_z", "realized_vol_z", "dvol_z"), 3.5)
        _set_matching(("max_ret_sigma", "novelty_z"), 4.2)
        _set_matching(("event_jump",), True)
        _set_cf("cf_rv_z", 3.5)
        _set_cf("cf_novelty_z", 4.2)
        _set_cf("cf_event_jump", True)
    elif kind == "quiet_compression":
        _set_matching(("rv_z", "vol_z", "realized_vol_z", "dvol_z"), -2.2)
        _set_matching(("range_cost_ratio",), 0.4)
        _set_matching(("max_ret_sigma", "novelty_z"), 0.1)
        _set_matching(("event_jump",), False)
        _set_cf("cf_rv_z", -2.2)
        _set_cf("cf_novelty_z", 0.1)
        _set_cf("cf_event_jump", False)
        _set_cf("cf_range_cost_ratio", 0.4)
    elif kind == "dispersion_decoupling":
        _set_matching(("rv_z", "vol_z", "realized_vol_z"), 0.1)
        _set_matching(("disp",), 2.8)
        _set_matching(("sync",), 0.12)
        _set_matching(("event_jump",), False)
        _set_cf("cf_rv_z", 0.1)
        _set_cf("cf_disp_z", 2.8)
        _set_cf("cf_sync", 0.12)
        _set_cf("cf_event_jump", False)
    elif kind == "trend_persistence_surge":
        _set_matching(("rv_z", "vol_z", "realized_vol_z"), 0.2)
        _set_matching(("path_efficiency", "trend_strength", "er_"), 0.88)
        _set_matching(("sync",), 0.65)
        _set_matching(("event_jump",), False)
        _set_cf("cf_rv_z", 0.2)
        _set_cf("cf_er", 0.88)
        _set_cf("cf_vr", 1.55)
        _set_cf("cf_sync", 0.65)
        _set_cf("cf_event_jump", False)
    elif kind == "macro_shock_stress":
        _set_matching(("imminent_macro_4h", "imminent_macro_24h"), True)
        _set_matching(("hours_to_macro_event",), 0.5)
        _set_cf("cf_macro_shock_z", 3.2)
        _set_cf("cf_liquidity_stress", 0.90)
        existing_ids = {item.signal_id for item in events}
        sig_id = "cf_macro_shock_ev"
        if sig_id not in existing_ids:
            events.append(
                SignalItem.build(
                    signal_id=sig_id,
                    source="synthetic_perturbation",
                    published_utc=packet.as_of_utc - timedelta(minutes=10),
                    ingested_utc=packet.as_of_utc - timedelta(minutes=9),
                    summary=(
                        "Synthetic severe policy surprise and liquidity contraction shock "
                        "injected prior to decision boundary."
                    ),
                    payload={"shock_z": 3.2, "liquidity_stress": 0.90},
                )
            )
    else:
        raise ValueError(f"unsupported perturbation kind {kind!r}")

    return micro, exo, tuple(events)


_PERTURBATION_META: dict[
    PerturbationKind,
    tuple[tuple[RegimeState, ...], Literal["increase", "decrease", "any"], str],
] = {
    "vol_stress_spike": (
        ("STRESS_LIQUIDITY",),
        "increase",
        "Inject +3.5 sigma realized volatility and jump alert; STRESS_LIQUIDITY and hazard must rise.",
    ),
    "quiet_compression": (
        ("QUIET_ILLIQUID",),
        "any",
        "Compress realized volatility to -2.2 sigma and sub-cost range; QUIET_ILLIQUID must rise.",
    ),
    "dispersion_decoupling": (
        ("DISPERSION_IDIO",),
        "any",
        "Spike cross-sectional dispersion and collapse sync under calm vol; DISPERSION_IDIO must rise.",
    ),
    "trend_persistence_surge": (
        ("TREND_ORDERLY",),
        "any",
        "Raise path efficiency to 0.88 and variance ratio to 1.55; TREND_ORDERLY must rise.",
    ),
    "macro_shock_stress": (
        ("STRESS_LIQUIDITY",),
        "increase",
        "Inject severe synthetic macro shock and liquidity stress; STRESS_LIQUIDITY and hazard must rise.",
    ),
}


def generate_perturbation_suite(
    packets: Sequence[MarketPacket],
    *,
    kinds: Sequence[PerturbationKind] = PERTURBATION_KINDS,
    max_base_packets: int | None = None,
) -> tuple[PerturbationCase, ...]:
    """Generate paired counterfactual perturbations preserving de-identification invariants."""
    selected = list(packets)
    if max_base_packets is not None and max_base_packets > 0 and len(selected) > max_base_packets:
        step = max(1, len(selected) // max_base_packets)
        selected = selected[::step][:max_base_packets]

    cases: list[PerturbationCase] = []
    for pkt in selected:
        for kind in kinds:
            micro, exo, events = _apply_perturbation_overrides(pkt, kind)
            perturbed = MarketPacket.build(
                track_id=pkt.track_id,
                as_of_utc=pkt.as_of_utc,
                horizon=pkt.horizon,
                universe=pkt.universe,
                market_microstructure=micro,
                structured_exogenous=exo,
                semantic_events=events,
                missing_sources=pkt.missing_sources,
                is_deidentified=pkt.is_deidentified,
            )
            if pkt.is_deidentified:
                audit = audit_no_leakage(perturbed)
                if not audit.clean:
                    raise ValueError(
                        "counterfactual perturbation broke de-identification: "
                        + "; ".join(audit.findings)
                    )
            expected_states, expected_hazard, desc = _PERTURBATION_META[kind]
            cases.append(
                PerturbationCase(
                    case_id=f"{pkt.packet_id[:12]}:{kind}",
                    base_packet_id=pkt.packet_id,
                    kind=kind,
                    perturbed_packet=perturbed,
                    expected_increased_states=expected_states,
                    expected_hazard_direction=expected_hazard,
                    description=desc,
                )
            )
    return tuple(cases)


def evaluate_counterfactual_sensitivity(
    base_predictions: Mapping[str, RegimeForecast],
    cases: Sequence[PerturbationCase],
    perturbed_predictions: Mapping[str, RegimeForecast],
    *,
    min_delta: float = 0.02,
    min_pass_rate: float = 0.90,
) -> CounterfactualAuditResult:
    """Audit whether predicted state & hazard probabilities respond monotonically."""
    if not cases:
        raise ValueError("cases cannot be empty")
    if not math.isfinite(min_delta) or min_delta < 0.0:
        raise ValueError("min_delta must be finite and >= 0")
    if not math.isfinite(min_pass_rate) or not (0.0 <= min_pass_rate <= 1.0):
        raise ValueError("min_pass_rate must lie in [0, 1]")

    passed = 0
    failed_ids: list[str] = []
    per_kind_counts: dict[PerturbationKind, list[int]] = {}

    for case in cases:
        base_pred = base_predictions.get(case.base_packet_id)
        pert_pred = perturbed_predictions.get(case.case_id)
        ok = False
        if base_pred is not None and pert_pred is not None:
            base_mass = sum(
                base_pred.state_probabilities[s] for s in case.expected_increased_states
            )
            pert_mass = sum(
                pert_pred.state_probabilities[s] for s in case.expected_increased_states
            )
            state_ok = (pert_mass - base_mass) >= min_delta
            if case.expected_hazard_direction == "increase":
                hazard_ok = (pert_pred.transition_hazard - base_pred.transition_hazard) >= min_delta
            elif case.expected_hazard_direction == "decrease":
                hazard_ok = (base_pred.transition_hazard - pert_pred.transition_hazard) >= min_delta
            else:
                hazard_ok = True
            ok = state_ok and hazard_ok

        counts = per_kind_counts.setdefault(case.kind, [0, 0])
        counts[1] += 1
        if ok:
            passed += 1
            counts[0] += 1
        else:
            failed_ids.append(case.case_id)

    total = len(cases)
    pass_rate = passed / total
    per_kind_rate: dict[PerturbationKind, float] = {
        k: (vals[0] / vals[1]) if vals[1] > 0 else 0.0 for k, vals in per_kind_counts.items()
    }
    return CounterfactualAuditResult(
        total_cases=total,
        passed_cases=passed,
        pass_rate=pass_rate,
        min_pass_rate=min_pass_rate,
        meets_threshold=(pass_rate >= min_pass_rate),
        per_kind_pass_rate=per_kind_rate,
        failed_case_ids=tuple(failed_ids),
    )
