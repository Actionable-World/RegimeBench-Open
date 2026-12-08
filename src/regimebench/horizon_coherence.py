"""Cross-horizon coherence diagnostics comparing paired 4h and 24h forecasts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from regimebench.schemas import MarketPacket, RegimeForecast, StrictModel, TrackId


class HorizonCoherenceReport(StrictModel):
    """Consistency diagnostic across paired `(track_id, as_of_utc)` 4h and 24h forecasts."""

    n_pairs: int
    hazard_monotonicity_rate: float
    no_contradiction_rate: float
    bss_4h: float
    bss_24h: float
    horizon_skill_floor: float
    horizon_skill_gap: float
    coherence_score: float


def compute_horizon_coherence(
    forecasts_4h: Sequence[RegimeForecast],
    forecasts_24h: Sequence[RegimeForecast],
    packets_by_id: Mapping[str, MarketPacket],
    *,
    bss_4h: float,
    bss_24h: float,
    pair_key_by_packet_id: Mapping[str, str] | None = None,
) -> HorizonCoherenceReport:
    """Evaluate hazard monotonicity and logical consistency between 4h and 24h calls."""
    idx_4h: dict[tuple[TrackId, str], RegimeForecast] = {}
    for fc in forecasts_4h:
        key_str = (
            pair_key_by_packet_id[fc.packet_id]
            if pair_key_by_packet_id and fc.packet_id in pair_key_by_packet_id
            else fc.as_of_utc.isoformat()
        )
        idx_4h[(fc.track_id, key_str)] = fc

    idx_24h: dict[tuple[TrackId, str], RegimeForecast] = {}
    for fc in forecasts_24h:
        key_str = (
            pair_key_by_packet_id[fc.packet_id]
            if pair_key_by_packet_id and fc.packet_id in pair_key_by_packet_id
            else fc.as_of_utc.isoformat()
        )
        idx_24h[(fc.track_id, key_str)] = fc

    shared_keys = sorted(set(idx_4h.keys()) & set(idx_24h.keys()))

    if not shared_keys:
        return HorizonCoherenceReport(
            n_pairs=0,
            hazard_monotonicity_rate=1.0,
            no_contradiction_rate=1.0,
            bss_4h=bss_4h,
            bss_24h=bss_24h,
            horizon_skill_floor=min(bss_4h, bss_24h),
            horizon_skill_gap=abs(bss_4h - bss_24h),
            coherence_score=50.0,
        )

    mono_ok = 0
    non_contra_ok = 0

    for key in shared_keys:
        f4 = idx_4h[key]
        f24 = idx_24h[key]
        if f24.transition_hazard >= f4.transition_hazard - 0.05:
            mono_ok += 1

        pkt24 = packets_by_id.get(f24.packet_id)
        imminent_macro = False
        if pkt24 is not None:
            raw_flag = pkt24.structured_exogenous.get("imminent_macro_24h")
            if f24.horizon != "24h" and raw_flag is None:
                raw_flag = pkt24.structured_exogenous.get("imminent_macro_4h")
            imminent_macro = bool(raw_flag)

        contradictory = (
            f4.state_probabilities["QUIET_ILLIQUID"] >= 0.70
            and f24.state_probabilities["STRESS_LIQUIDITY"] >= 0.70
            and not imminent_macro
        )
        if not contradictory:
            non_contra_ok += 1

    n_pairs = len(shared_keys)
    mono_rate = mono_ok / n_pairs
    no_contra_rate = non_contra_ok / n_pairs
    skill_penalty = min(20.0, abs(bss_4h - bss_24h) * 50.0)
    coherence_score = max(
        0.0,
        min(100.0, 100.0 * (0.5 * mono_rate + 0.5 * no_contra_rate) - skill_penalty),
    )

    return HorizonCoherenceReport(
        n_pairs=n_pairs,
        hazard_monotonicity_rate=mono_rate,
        no_contradiction_rate=no_contra_rate,
        bss_4h=bss_4h,
        bss_24h=bss_24h,
        horizon_skill_floor=min(bss_4h, bss_24h),
        horizon_skill_gap=abs(bss_4h - bss_24h),
        coherence_score=coherence_score,
    )
