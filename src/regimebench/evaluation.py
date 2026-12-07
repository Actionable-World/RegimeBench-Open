"""End-to-end submission evaluation, independent verification, and leaderboard builder."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from regimebench.baselines.climatology import ClimatologyBaseline, SessionClimatologyBaseline
from regimebench.calibration import compute_ece, cross_validated_calibration
from regimebench.corpus import SealedCorpus, load_sealed_corpus
from regimebench.counterfactuals import PerturbationCase, evaluate_counterfactual_sensitivity
from regimebench.economic_utility import (
    EconomicUtilityReport,
    EconomicWindowInput,
    compute_economic_utility,
)
from regimebench.horizon_coherence import HorizonCoherenceReport, compute_horizon_coherence
from regimebench.pareto import ParetoStats, compute_pareto_stats, mark_pareto_frontier
from regimebench.schemas import (
    CATEGORY_LABELS,
    METHOD_TYPE_LABELS,
    VERIFICATION_LABELS,
    Horizon,
    RegimeForecast,
    StrictModel,
    SubmissionMetadata,
    TrackId,
    audit_gate_a,
)
from regimebench.scoring import (
    SliceScorecard,
    circular_block_bootstrap_diff,
    compute_diagnostic_axes,
    compute_multiclass_brier_report,
    compute_regime_index,
    multiclass_brier_losses,
)


class CompositeScorecard(StrictModel):
    """Full verified multi-track, dual-horizon submission scorecard."""

    schema_version: int = 1
    metadata: SubmissionMetadata
    evaluated_utc: datetime
    composite_regime_index: float
    worst_track_index: float
    track_indices: dict[TrackId, float]
    horizon_indices: dict[Horizon, float]
    mean_bss: float
    mean_brier: float
    mean_ece: float
    mean_stress_bss: float
    mean_transition_bss: float
    cf_pass_rate: float | None
    uncertainty_spearman: float | None
    gate_a_pass_rate: float
    slices: tuple[SliceScorecard, ...]
    economic_utility: dict[str, EconomicUtilityReport]
    horizon_coherence: dict[str, HorizonCoherenceReport]
    pareto: ParetoStats
    is_pareto_optimal: bool = False


def _compute_reference_baselines(
    corpus: SealedCorpus,
    track_id: TrackId,
    horizon: Horizon,
) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]:
    train_w = corpus.slice_windows(track_id, horizon, "train")
    test_w = corpus.slice_windows(track_id, horizon, "test")
    sess_preds, _ = SessionClimatologyBaseline().fit_and_predict(train_w, test_w)
    glob_preds, _ = ClimatologyBaseline().fit_and_predict(train_w, test_w)
    return sess_preds, glob_preds


def score_submission(
    *,
    metadata: SubmissionMetadata,
    corpus: SealedCorpus,
    forecasts_by_packet_id: Mapping[str, RegimeForecast],
    cf_forecasts_by_case_id: Mapping[str, RegimeForecast] = (),  # type: ignore[assignment]
    n_boot: int = 1000,
) -> CompositeScorecard:
    """Compute canonical `CompositeScorecard` directly from raw prediction objects."""
    tracks = corpus.manifest.tracks
    horizons = corpus.manifest.horizons
    slices: list[SliceScorecard] = []
    econ_reports: dict[str, EconomicUtilityReport] = {}
    all_test_forecasts: list[RegimeForecast] = []
    packets_by_id = corpus.all_packets_by_id()
    pair_key_by_pid: dict[str, str] = {}

    for w in corpus.windows:
        if w.split == "test":
            pair_key_by_pid[w.packet.packet_id] = w.pair_id

    for tr in tracks:
        for hz in horizons:
            test_w = corpus.slice_windows(tr, hz, "test")
            if not test_w:
                continue
            sess_ref, glob_ref = _compute_reference_baselines(corpus, tr, hz)

            cand_preds: list[RegimeForecast] = []
            for w in test_w:
                pid = w.packet.packet_id
                fc = forecasts_by_packet_id.get(pid)
                if fc is None:
                    raise ValueError(f"missing prediction for {tr}/{hz} packet {pid}")
                cand_preds.append(fc)
                all_test_forecasts.append(fc)

            cand_probs = [fc.state_probabilities for fc in cand_preds]
            outcomes = [w.ground_truth_state for w in test_w]
            sess_probs = [sess_ref[w.packet.packet_id].state_probabilities for w in test_w]
            glob_probs = [glob_ref[w.packet.packet_id].state_probabilities for w in test_w]
            hazards = [fc.transition_hazard for fc in cand_preds]
            trans_y = [w.transition_realized for w in test_w]
            uncs = [fc.epistemic_uncertainty for fc in cand_preds]

            brier_rep = compute_multiclass_brier_report(
                cand_probs,
                outcomes,
                session_clim_probs=sess_probs,
                global_clim_probs=glob_probs,
                candidate_hazards=hazards,
                transition_outcomes=trans_y,
                epistemic_uncertainties=uncs,
            )

            cand_losses = multiclass_brier_losses(cand_probs, outcomes)
            sess_losses = multiclass_brier_losses(sess_probs, outcomes)
            boot_sess = circular_block_bootstrap_diff(
                cand_losses,
                sess_losses,
                block_len=6,
                n_boot=n_boot,
                seed=42,
            )

            top1_probs = [fc.state_probabilities[fc.regime_state] for fc in cand_preds]
            top1_hits = [
                1 if fc.regime_state == y else 0 for fc, y in zip(cand_preds, outcomes, strict=True)
            ]
            ece_rep = compute_ece(top1_probs, top1_hits)
            cal_cmp = cross_validated_calibration(top1_probs, top1_hits, method="isotonic")

            gate_passes = sum(
                1
                for w, fc in zip(test_w, cand_preds, strict=True)
                if audit_gate_a(w.packet, fc).passed
            )
            gate_rate = gate_passes / len(test_w)

            cf_cases: tuple[PerturbationCase, ...] = corpus.counterfactual_cases(tr, hz)
            cf_audit = None
            if cf_cases and cf_forecasts_by_case_id:
                slice_cf_preds = {
                    case.case_id: cf_forecasts_by_case_id[case.case_id]
                    for case in cf_cases
                    if case.case_id in cf_forecasts_by_case_id
                }
                if len(slice_cf_preds) == len(cf_cases):
                    cf_audit = evaluate_counterfactual_sensitivity(
                        forecasts_by_packet_id,
                        cf_cases,
                        slice_cf_preds,
                    )

            reg_idx = compute_regime_index(brier_rep.bss_vs_session_clim)
            axes = compute_diagnostic_axes(
                brier_report=brier_rep,
                ece_top1=ece_rep,
                counterfactual_audit=cf_audit,
            )
            slices.append(
                SliceScorecard(
                    track_id=tr,
                    horizon=hz,
                    corpus_sha256=corpus.manifest.dataset_sha256,
                    n_windows=len(test_w),
                    regime_index=reg_idx,
                    axes=axes,
                    brier_report=brier_rep,
                    bootstrap_vs_session_clim=boot_sess,
                    ece_top1=ece_rep,
                    post_cal_comparison=cal_cmp,
                    gate_a_pass_rate=gate_rate,
                    counterfactual_audit=cf_audit,
                )
            )

            econ_inputs = [
                EconomicWindowInput(
                    packet_id=w.packet.packet_id,
                    track_id=tr,
                    horizon=hz,
                    forward_basket_return=w.forward_basket_return,
                    past_4h_return=w.past_4h_return,
                    ground_truth_state=w.ground_truth_state,
                )
                for w in test_w
            ]
            econ_reports[f"{tr}:{hz}"] = compute_economic_utility(cand_preds, econ_inputs)

    if not slices:
        raise ValueError("no slices could be scored")

    composite_idx = sum(s.regime_index for s in slices) / len(slices)
    worst_idx = min(s.regime_index for s in slices)

    track_indices: dict[TrackId, float] = {}
    for tr in tracks:
        tr_slices = [s for s in slices if s.track_id == tr]
        if tr_slices:
            track_indices[tr] = sum(s.regime_index for s in tr_slices) / len(tr_slices)

    horizon_indices: dict[Horizon, float] = {}
    for hz in horizons:
        hz_slices = [s for s in slices if s.horizon == hz]
        if hz_slices:
            horizon_indices[hz] = sum(s.regime_index for s in hz_slices) / len(hz_slices)

    # Horizon coherence per track + overall
    coherence_reports: dict[str, HorizonCoherenceReport] = {}
    for tr in tracks:
        s4 = next((s for s in slices if s.track_id == tr and s.horizon == "4h"), None)
        s24 = next((s for s in slices if s.track_id == tr and s.horizon == "24h"), None)
        if s4 is not None and s24 is not None:
            f4 = [fc for fc in all_test_forecasts if fc.track_id == tr and fc.horizon == "4h"]
            f24 = [fc for fc in all_test_forecasts if fc.track_id == tr and fc.horizon == "24h"]
            coherence_reports[tr] = compute_horizon_coherence(
                f4,
                f24,
                packets_by_id,
                bss_4h=s4.brier_report.bss_vs_session_clim,
                bss_24h=s24.brier_report.bss_vs_session_clim,
                pair_key_by_packet_id=pair_key_by_pid,
            )
    if coherence_reports:
        bss4_all = [s.brier_report.bss_vs_session_clim for s in slices if s.horizon == "4h"]
        bss24_all = [s.brier_report.bss_vs_session_clim for s in slices if s.horizon == "24h"]
        coherence_reports["overall"] = compute_horizon_coherence(
            [fc for fc in all_test_forecasts if fc.horizon == "4h"],
            [fc for fc in all_test_forecasts if fc.horizon == "24h"],
            packets_by_id,
            bss_4h=sum(bss4_all) / max(1, len(bss4_all)),
            bss_24h=sum(bss24_all) / max(1, len(bss24_all)),
            pair_key_by_packet_id=pair_key_by_pid,
        )

    cf_rates = [
        s.counterfactual_audit.pass_rate for s in slices if s.counterfactual_audit is not None
    ]
    uncs_all = [
        s.brier_report.uncertainty_error_spearman
        for s in slices
        if s.brier_report.uncertainty_error_spearman is not None
    ]
    trans_bss_all = [
        s.brier_report.transition_murphy.bss_vs_base
        for s in slices
        if s.brier_report.transition_murphy is not None
    ]

    return CompositeScorecard(
        metadata=metadata,
        evaluated_utc=datetime.now(tz=UTC),
        composite_regime_index=composite_idx,
        worst_track_index=worst_idx,
        track_indices=track_indices,
        horizon_indices=horizon_indices,
        mean_bss=sum(s.brier_report.bss_vs_session_clim for s in slices) / len(slices),
        mean_brier=sum(s.brier_report.multiclass_brier for s in slices) / len(slices),
        mean_ece=sum(s.ece_top1.ece for s in slices) / len(slices),
        mean_stress_bss=sum(s.brier_report.stress_murphy.bss_vs_base for s in slices) / len(slices),
        mean_transition_bss=(sum(trans_bss_all) / len(trans_bss_all) if trans_bss_all else 0.0),
        cf_pass_rate=(sum(cf_rates) / len(cf_rates)) if cf_rates else None,
        uncertainty_spearman=(sum(uncs_all) / len(uncs_all)) if uncs_all else None,
        gate_a_pass_rate=sum(s.gate_a_pass_rate for s in slices) / len(slices),
        slices=tuple(slices),
        economic_utility=econ_reports,
        horizon_coherence=coherence_reports,
        pareto=compute_pareto_stats(all_test_forecasts),
    )


def save_submission(
    *,
    out_dir: Path,
    scorecard: CompositeScorecard,
    forecasts_by_packet_id: Mapping[str, RegimeForecast],
    cf_forecasts_by_case_id: Mapping[str, RegimeForecast] = (),  # type: ignore[assignment]
) -> None:
    """Persist metadata, raw prediction ledger, CF predictions, and verified scorecard."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metadata.json").write_text(
        scorecard.metadata.model_dump_json(indent=2), encoding="utf-8"
    )
    (out_dir / "scorecard.json").write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for pid in sorted(forecasts_by_packet_id.keys()):
            f.write(forecasts_by_packet_id[pid].model_dump_json() + "\n")

    with (out_dir / "cf_predictions.jsonl").open("w", encoding="utf-8") as f:
        for cid in sorted(cf_forecasts_by_case_id.keys()):
            row = {
                "case_id": cid,
                "forecast": cf_forecasts_by_case_id[cid].model_dump(mode="json"),
            }
            f.write(json.dumps(row) + "\n")


def load_and_verify_submission(
    submission_dir: Path,
    *,
    corpus: SealedCorpus | None = None,
    corpus_dir: Path | None = None,
    n_boot: int = 1000,
) -> CompositeScorecard:
    """Verify submission integrity and recompute all metrics from raw predictions."""
    meta_path = submission_dir / "metadata.json"
    sc_path = submission_dir / "scorecard.json"
    preds_path = submission_dir / "predictions.jsonl"
    cf_path = submission_dir / "cf_predictions.jsonl"

    if not meta_path.exists() or not preds_path.exists():
        raise FileNotFoundError(
            f"invalid submission directory (missing metadata/predictions): {submission_dir}"
        )

    meta = SubmissionMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
    loaded_corpus = corpus
    if loaded_corpus is None:
        if corpus_dir is None:
            raise ValueError("either `corpus` or `corpus_dir` must be provided")
        loaded_corpus = load_sealed_corpus(corpus_dir, verify_hashes=True)

    if meta.dataset_sha256 != loaded_corpus.manifest.dataset_sha256:
        raise ValueError(
            f"submission {meta.submission_id!r} dataset_sha256 {meta.dataset_sha256} "
            f"does not match corpus {loaded_corpus.manifest.dataset_sha256}"
        )

    preds: dict[str, RegimeForecast] = {}
    with preds_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                fc = RegimeForecast.model_validate_json(stripped)
                preds[fc.packet_id] = fc

    cf_preds: dict[str, RegimeForecast] = {}
    if cf_path.exists():
        with cf_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    raw = json.loads(stripped)
                    cf_preds[str(raw["case_id"])] = RegimeForecast.model_validate(raw["forecast"])

    recomputed = score_submission(
        metadata=meta,
        corpus=loaded_corpus,
        forecasts_by_packet_id=preds,
        cf_forecasts_by_case_id=cf_preds,
        n_boot=n_boot,
    )

    if sc_path.exists():
        recorded = CompositeScorecard.model_validate_json(sc_path.read_text(encoding="utf-8"))
        if not math.isclose(
            recomputed.composite_regime_index,
            recorded.composite_regime_index,
            rel_tol=1e-6,
            abs_tol=1e-6,
        ):
            raise ValueError(
                f"scorecard mismatch for {meta.submission_id!r}: "
                f"recomputed={recomputed.composite_regime_index:.6f} vs "
                f"recorded={recorded.composite_regime_index:.6f}"
            )
    return recomputed


def _build_md_table(entries: Sequence[CompositeScorecard]) -> str:
    header = (
        "| Rank | System | Category | Method Type | Regime Index | Floor | "
        "Crypto | Tokenized Stocks | 4h | 24h | BSS | ECE | CF Pass | Econ DD Red | Coherence | $/1k |\n"
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [header]
    for rank, sc in enumerate(entries, start=1):
        m = sc.metadata
        cat_lbl = CATEGORY_LABELS[m.category]
        crypto_idx = sc.track_indices.get("crypto-24x7", 50.0)
        stocks_idx = sc.track_indices.get("tokenized-stocks", 50.0)
        idx_4h = sc.horizon_indices.get("4h", 50.0)
        idx_24h = sc.horizon_indices.get("24h", 50.0)
        cf_str = f"{sc.cf_pass_rate * 100:.1f}%" if sc.cf_pass_rate is not None else "—"
        dd_vals = [r.drawdown_reduction_pct for r in sc.economic_utility.values()]
        mean_dd = sum(dd_vals) / len(dd_vals) if dd_vals else 0.0
        coh = sc.horizon_coherence.get("overall")
        coh_str = f"{coh.coherence_score:.1f}" if coh is not None else "—"
        pareto_star = " ★" if sc.is_pareto_optimal else ""
        rows.append(
            f"| {rank} | **{m.name}**{pareto_star} | {cat_lbl} | `{m.method_label}` | "
            f"**{sc.composite_regime_index:.2f}** | {sc.worst_track_index:.2f} | "
            f"{crypto_idx:.2f} | {stocks_idx:.2f} | {idx_4h:.2f} | {idx_24h:.2f} | "
            f"{sc.mean_bss:+.4f} | {sc.mean_ece:.4f} | {cf_str} | "
            f"{mean_dd:+.1f}% | {coh_str} | ${sc.pareto.cost_per_1k_usd:.2f} |"
        )
    return "\n".join(rows)


def build_leaderboard_artifacts(
    *,
    submissions_dir: Path,
    corpus_dir: Path,
    out_json: Path,
    out_md: Path,
    live_summary_path: Path | None = None,
) -> dict[str, object]:
    """Verify every submission directory and write `leaderboard.json` + `LEADERBOARD.md`."""
    corpus = load_sealed_corpus(corpus_dir, verify_hashes=True)
    sub_dirs = sorted({p.parent for p in submissions_dir.rglob("metadata.json")})
    if not sub_dirs:
        raise ValueError(f"no submissions found under {submissions_dir}")

    scorecards = [load_and_verify_submission(sdir, corpus=corpus, n_boot=1000) for sdir in sub_dirs]

    # Compute Pareto optimality separately inside each category
    pareto_ids: set[str] = set()
    for cat in ("models_ml", "agent_harness"):
        cat_cards = [c for c in scorecards if c.metadata.category == cat]
        pts = [
            (
                c.metadata.submission_id,
                c.composite_regime_index,
                c.pareto.cost_per_1k_usd,
                c.pareto.p50_latency_ms,
            )
            for c in cat_cards
        ]
        pareto_ids |= mark_pareto_frontier(pts)

    updated = [
        sc.model_copy(update={"is_pareto_optimal": sc.metadata.submission_id in pareto_ids})
        for sc in scorecards
    ]
    updated.sort(key=lambda c: c.composite_regime_index, reverse=True)

    live_data: dict[str, object] = {
        "status": "no_settled_windows_yet",
        "windows": [],
        "entries": [],
    }
    if live_summary_path is not None and live_summary_path.exists():
        live_data = json.loads(live_summary_path.read_text(encoding="utf-8"))

    payload: dict[str, object] = {
        "schema_version": 1,
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "authors": ["wenqingyu", "Sean"],
        "dataset": corpus.manifest.model_dump(mode="json"),
        "method_types": [
            {
                "id": mt,
                "label": METHOD_TYPE_LABELS[mt],
                "category": "agent_harness"
                if mt in ("open_harness", "closed_harness")
                else "models_ml",
            }
            for mt in METHOD_TYPE_LABELS
        ],
        "categories": CATEGORY_LABELS,
        "verification_labels": VERIFICATION_LABELS,
        "entries": [sc.model_dump(mode="json") for sc in updated],
        "live": live_data,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    models_ml = [c for c in updated if c.metadata.category == "models_ml"]
    agent_harness = [c for c in updated if c.metadata.category == "agent_harness"]
    md_lines = [
        "# RegimeBench-Open Leaderboard",
        "",
        f"- **Dataset:** `{corpus.manifest.dataset_version}` (`sha256:{corpus.manifest.dataset_sha256[:16]}...`)  ",
        f"- **Tracks:** `crypto-24x7` ({corpus.manifest.source_summary.get('crypto_range_utc', '')}), "
        f"`tokenized-stocks` ({corpus.manifest.source_summary.get('tokenized_stocks_range_utc', '')})  ",
        "- **Horizons:** `4h` & `24h` (equal-weight composite; anchor `50.0 = Session Climatology`)  ",
        "- **Authors:** `wenqingyu`, `Sean`  ",
        "",
        "## Method-Type Classification Legend",
        "",
        "| Label | Category | Description |",
        "|---|---|---|",
        "| `Non-LLM Baseline` | Models & ML | Empirical climatology, session-bucket priors, EWMA-Markov filters |",
        "| `Non-LLM Algorithm` | Models & ML | Strictly walk-forward tabular ML (GBDT / HistGBM / LightGBM / CatBoost) |",
        "| `Zero-Shot Model` | Models & ML | Raw LLM evaluated with minimal schema-only prompt |",
        "| `Fair-Prompt LLM` | Models & ML | Single-pass LLM using the standardized open domain rubric |",
        "| `Fine-Tuned / Distilled Model` | Models & ML | Domain fine-tuned or distilled local model weights |",
        "| `Open Agent Harness` | Agent / Harness | Multi-step agentic/deliberation/calibration scaffold with public code & prompts |",
        "| `Proprietary Harness` | Agent / Harness | Closed-source scaffold verified via Live commit-before-close + trace audits |",
        "",
        "## All Verified Submissions (Composite Ranking)",
        "",
        _build_md_table(updated),
        "",
        "## Track A — Models & ML",
        "",
        _build_md_table(models_ml) if models_ml else "_No Models & ML entries yet._",
        "",
        "## Track B — Agent / Harness",
        "",
        _build_md_table(agent_harness) if agent_harness else "_No Agent / Harness entries yet._",
        "",
        "_★ marks non-dominated entries on the Skill / Cost / Latency Pareto frontier within their category._",
        "",
    ]
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    return payload
