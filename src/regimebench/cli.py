"""Command-line interface (`regimebench`) for collection, evaluation, verification & Live."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Protocol

import typer
from rich.console import Console
from rich.table import Table

from regimebench.adapters.batching import run_resumable_batched_eval
from regimebench.adapters.llm import PROMPT_MODE_TO_METHOD_TYPE, PromptMode, build_adapter
from regimebench.baselines.climatology import ClimatologyBaseline, SessionClimatologyBaseline
from regimebench.baselines.ewma_markov import EwmaMarkovBaseline
from regimebench.baselines.gbdt import WalkForwardGBDTBaseline
from regimebench.baselines.micro_baselines import (
    HawkesMicrostructureBaseline,
    MultiHorizonRidgeBaseline,
)
from regimebench.corpus import (
    CorpusWindowRecord,
    collect_and_seal_micro_corpus,
    collect_and_seal_replay_corpus,
    load_sealed_corpus,
)
from regimebench.evaluation import (
    build_leaderboard_artifacts,
    load_and_verify_submission,
    save_submission,
    score_submission,
)
from regimebench.harnesses.hybrid_harness import OpenHybridHarness
from regimebench.harnesses.starter_harness import OpenStarterHarness
from regimebench.live.runner import run_live_settlement, run_live_snapshot
from regimebench.schemas import (
    ALL_TRACK_IDS,
    METHOD_TYPE_CATEGORY,
    METHOD_TYPE_LABELS,
    EvalMode,
    Horizon,
    MarketPacket,
    MethodType,
    RegimeForecast,
    SubmissionMetadata,
    TrackId,
)
from regimebench.taxonomy import ALL_HORIZONS, HORIZONS, INTRADAY_HORIZONS


class _BaselineRunner(Protocol):
    name: str
    method_type: MethodType

    def fit_and_predict(
        self,
        train_windows: Sequence[CorpusWindowRecord],
        test_windows: Sequence[CorpusWindowRecord],
        cf_packets: Sequence[MarketPacket] = (),
    ) -> tuple[dict[str, RegimeForecast], dict[str, RegimeForecast]]: ...


app = typer.Typer(
    name="regimebench",
    help="RegimeBench-Open: Contamination-resistant market regime forecasting benchmark.",
    no_args_is_help=True,
)
leaderboard_app = typer.Typer(help="Build and inspect leaderboard artifacts.")
live_app = typer.Typer(help="Operate RegimeBench-Live commit-before-close cycles.")
app.add_typer(leaderboard_app, name="leaderboard")
app.add_typer(live_app, name="live")

console = Console()


def _parse_tracks(
    track: str,
    *,
    default_tracks: tuple[TrackId, ...] = ALL_TRACK_IDS,
) -> tuple[TrackId, ...]:
    normalized = track.strip()
    if normalized == "auto":
        return default_tracks
    if normalized == "all":
        return default_tracks
    parts = [part.strip() for part in normalized.split(",") if part.strip()]
    if parts and all(part in ALL_TRACK_IDS for part in parts):
        deduped: list[TrackId] = []
        for part in parts:
            tid: TrackId = part  # type: ignore[assignment]
            if tid not in deduped:
                deduped.append(tid)
        return tuple(deduped)
    raise typer.BadParameter(f"track must be `auto`, `all`, or from {ALL_TRACK_IDS}, got {track!r}")


def _parse_horizons(
    horizon: str,
    *,
    default_horizons: tuple[Horizon, ...] = HORIZONS,
) -> tuple[Horizon, ...]:
    normalized = horizon.strip()
    if normalized == "auto":
        return default_horizons
    if normalized == "all":
        return ALL_HORIZONS
    if normalized == "both":
        return HORIZONS
    if normalized == "micro":
        return INTRADAY_HORIZONS
    parts = [part.strip() for part in normalized.split(",") if part.strip()]
    if parts and all(part in ALL_HORIZONS for part in parts):
        deduped: list[Horizon] = []
        for part in parts:
            hz: Horizon = part  # type: ignore[assignment]
            if hz not in deduped:
                deduped.append(hz)
        return tuple(deduped)
    raise typer.BadParameter(
        f"horizon must be `auto`, `all`, `both`, `micro`, or from {ALL_HORIZONS}, got {horizon!r}"
    )


@app.command()
def collect(
    output: Annotated[Path, typer.Option(help="Output directory for sealed dataset.")] = Path(
        "datasets/replay-v1"
    ),
    version: Annotated[str, typer.Option(help="Dataset version string.")] = "replay-v1",
    lookback_days: Annotated[
        int, typer.Option(help="Historical days to fetch (<=208 on HL).")
    ] = 205,
    test_windows: Annotated[int, typer.Option(help="Held-out OOS test windows per slice.")] = 240,
    cf_base_packets: Annotated[
        int, typer.Option(help="Base packets x5 for CF suite per slice.")
    ] = 5,
    cache_dir: Annotated[Path, typer.Option(help="HTTP response cache dir.")] = Path(
        ".cache/regimebench"
    ),
) -> None:
    """Fetch public Hyperliquid + Deribit data and seal `Replay-v1`."""
    console.print(f"[bold cyan]Collecting public feeds into {output}...[/bold cyan]")
    manifest = collect_and_seal_replay_corpus(
        output_dir=output,
        dataset_version=version,
        lookback_days=lookback_days,
        test_windows_per_slice=test_windows,
        max_cf_base_packets=cf_base_packets,
        cache_dir=cache_dir,
    )
    console.print(
        f"[green]✓ Sealed `{manifest.dataset_version}` "
        f"(sha256: {manifest.dataset_sha256[:16]}..., "
        f"test={manifest.counts['test_windows']}, cf={manifest.counts['counterfactual_cases']})[/green]"
    )


@app.command(name="collect-micro")
def collect_micro(
    output: Annotated[Path, typer.Option(help="Output directory for sealed micro dataset.")] = Path(
        "datasets/replay-micro-v1"
    ),
    version: Annotated[str, typer.Option(help="Dataset version string.")] = "replay-micro-v1",
    test_5m: Annotated[int, typer.Option(help="OOS test windows per track for 5m.")] = 240,
    test_30m: Annotated[int, typer.Option(help="OOS test windows per track for 30m.")] = 240,
    test_1h: Annotated[int, typer.Option(help="OOS test windows per track for 1h.")] = 120,
    cf_base_packets: Annotated[
        int, typer.Option(help="Base packets x5 for CF suite per slice.")
    ] = 5,
    cache_dir: Annotated[Path, typer.Option(help="HTTP response cache dir.")] = Path(
        ".cache/regimebench"
    ),
) -> None:
    """Fetch public Hyperliquid 1m/5m candles + Deribit DVOL and seal `Replay-Micro-v1`."""
    console.print(f"[bold cyan]Collecting intraday 1m/5m feeds into {output}...[/bold cyan]")
    manifest = collect_and_seal_micro_corpus(
        output_dir=output,
        dataset_version=version,
        test_windows_5m=test_5m,
        test_windows_30m=test_30m,
        test_windows_1h=test_1h,
        max_cf_base_packets=cf_base_packets,
        cache_dir=cache_dir,
    )
    console.print(
        f"[green]✓ Sealed `{manifest.dataset_version}` "
        f"(sha256: {manifest.dataset_sha256[:16]}..., "
        f"test={manifest.counts['test_windows']}, cf={manifest.counts['counterfactual_cases']})[/green]"
    )


@app.command(name="eval")
def evaluate_cmd(
    out: Annotated[Path, typer.Option(help="Output directory for submission artifacts.")],
    submission_id: Annotated[str, typer.Option(help="Unique snake/kebab submission ID.")],
    dataset: Annotated[Path, typer.Option(help="Sealed dataset directory.")] = Path(
        "datasets/replay-v1"
    ),
    track: Annotated[
        str,
        typer.Option(
            help="auto | all | crypto-24x7 | tokenized-stocks | commodities-fx (or comma-separated)"
        ),
    ] = "auto",
    horizon: Annotated[
        str, typer.Option(help="auto | all | both | micro | 5m | 30m | 1h | 4h | 24h")
    ] = "auto",
    baseline: Annotated[
        str | None,
        typer.Option(
            help="Built-in baseline: climatology | session-climatology | ewma-markov | hawkes-micro | intraday-ridge | walkforward-gbdt | starter-harness-deterministic"
        ),
    ] = None,
    adapter: Annotated[
        str | None,
        typer.Option(
            help="Model adapter: anthropic | openai | openrouter | google | ollama | mlx | python | claude-cli | codex-cli"
        ),
    ] = None,
    model: Annotated[
        str | None, typer.Option(help="Model identifier or python module:callable.")
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option(help="Optional custom OpenAI-compatible/MLX/Ollama endpoint URL."),
    ] = None,
    prompt_mode: Annotated[
        str,
        typer.Option(
            help="Prompt mode for LLM adapters: raw | fair | starter-harness | hybrid-harness"
        ),
    ] = "fair",
    method_type: Annotated[
        MethodType | None,
        typer.Option(
            help="Explicit method type: non_llm_baseline | non_llm_algorithm | zero_shot_model | fair_prompt_model | fine_tuned_model | open_harness | closed_harness"
        ),
    ] = None,
    name: Annotated[str | None, typer.Option(help="Display name on leaderboard.")] = None,
    authors: Annotated[str, typer.Option(help="Comma-separated author names.")] = "Thomas,Sean",
    repo_url: Annotated[str, typer.Option(help="Reference repository or URL.")] = (
        "https://github.com/Actionable-World/RegimeBench-Open"
    ),
    skip_cf: Annotated[bool, typer.Option(help="Skip counterfactual evaluation.")] = False,
    n_boot: Annotated[int, typer.Option(help="Block-bootstrap resamples.")] = 1000,
    batch_size: Annotated[
        int | None,
        typer.Option(help="Packets per prompt call (default: 10 for CLIs, 1 for HTTP/Python)."),
    ] = None,
    concurrency: Annotated[
        int | None,
        typer.Option(
            help="Parallel worker count for adapter eval (default: 4 for CLIs, 6 for HTTP)."
        ),
    ] = None,
    effort: Annotated[
        str, typer.Option(help="CLI reasoning effort (`low` | `medium` | `high`).")
    ] = "low",
    resume: Annotated[
        bool, typer.Option(help="Resume from `<out>/checkpoint.jsonl` if present.")
    ] = True,
) -> None:
    """Evaluate a baseline, LLM adapter, or starter harness on a sealed dataset."""
    if baseline is None and adapter is None:
        raise typer.BadParameter("Specify either `--baseline` or `--adapter`.")
    if baseline is not None and adapter is not None:
        raise typer.BadParameter("Specify only one of `--baseline` or `--adapter`.")

    corpus = load_sealed_corpus(dataset, verify_hashes=True)
    tracks = _parse_tracks(track, default_tracks=corpus.manifest.tracks)
    horizons = _parse_horizons(horizon, default_horizons=corpus.manifest.horizons)

    forecasts: dict[str, RegimeForecast] = {}
    cf_forecasts: dict[str, RegimeForecast] = {}
    resolved_name = name
    resolved_mt: MethodType
    provider_str = "builtin"
    model_str = baseline or ""
    open_weights = True
    open_harness = True

    if baseline is not None:
        runner_map: dict[str, _BaselineRunner] = {
            "climatology": ClimatologyBaseline(),  # type: ignore[dict-item]
            "session-climatology": SessionClimatologyBaseline(),  # type: ignore[dict-item]
            "ewma-markov": EwmaMarkovBaseline(),  # type: ignore[dict-item]
            "hawkes-micro": HawkesMicrostructureBaseline(),  # type: ignore[dict-item]
            "intraday-ridge": MultiHorizonRidgeBaseline(),  # type: ignore[dict-item]
            "walkforward-gbdt": WalkForwardGBDTBaseline(backend="sklearn"),  # type: ignore[dict-item]
            "starter-harness-deterministic": OpenStarterHarness(adapter=None),  # type: ignore[dict-item]
        }
        if baseline not in runner_map:
            raise typer.BadParameter(
                f"Unknown baseline {baseline!r}; choose from {list(runner_map)}"
            )
        runner = runner_map[baseline]
        resolved_mt = method_type or runner.method_type
        resolved_name = resolved_name or runner.name
        provider_str = "regimebench-builtin"
        model_str = baseline

        for tr in tracks:
            for hz in horizons:
                train_w = corpus.slice_windows(tr, hz, "train")
                test_w = corpus.slice_windows(tr, hz, "test")
                cf_cases = () if skip_cf else corpus.counterfactual_cases(tr, hz)
                cf_pkts = [c.perturbed_packet for c in cf_cases]
                p_map, cf_p_map = runner.fit_and_predict(train_w, test_w, cf_pkts)
                forecasts.update(p_map)
                for case in cf_cases:
                    cf_forecasts[case.case_id] = cf_p_map[case.perturbed_packet.packet_id]
    else:
        assert adapter is not None
        if not model:
            raise typer.BadParameter("`--model` is required when using `--adapter`.")
        provider_str = adapter
        model_str = model
        open_weights = adapter in ("ollama", "mlx")
        is_cli = adapter in ("claude-cli", "codex-cli")
        eff_batch = batch_size if batch_size is not None else (10 if is_cli else 1)
        eff_conc = concurrency if concurrency is not None else (4 if is_cli else 6)
        ckpt_path = out / "checkpoint.jsonl"

        last_pct = [-10]

        def _on_progress(done: int, total: int) -> None:
            pct = int((done / max(1, total)) * 100)
            if done == 0 or done == total or pct >= last_pct[0] + 10:
                last_pct[0] = pct
                console.print(f"[cyan]Progress `{submission_id}`: {done}/{total} ({pct}%)[/cyan]")

        if prompt_mode == "hybrid-harness":
            hybrid_adp = build_adapter(
                adapter, model_id=model, prompt_mode="fair", base_url=base_url, effort=effort
            )
            hybrid_harness = OpenHybridHarness(adapter=hybrid_adp)
            resolved_mt = method_type or "open_harness"
            resolved_name = resolved_name or hybrid_harness.name
            open_harness = True
            forecasts, cf_forecasts = hybrid_harness.evaluate_corpus(
                corpus=corpus,
                tracks=tracks,
                horizons=horizons,
                checkpoint_path=ckpt_path,
                batch_size=eff_batch,
                concurrency=eff_conc,
                include_cf=not skip_cf,
                resume=resume,
                progress_cb=_on_progress,
            )
        else:
            batch_fn = None
            if prompt_mode == "starter-harness":
                if adapter in ("python", "claude-cli", "codex-cli"):
                    raise typer.BadParameter("`starter-harness` mode requires an HTTP LLM adapter.")
                http_adp = build_adapter(
                    adapter, model_id=model, prompt_mode="fair", base_url=base_url
                )
                harness = OpenStarterHarness(adapter=http_adp)  # type: ignore[arg-type]
                resolved_mt = method_type or "open_harness"
                resolved_name = resolved_name or harness.name
                open_harness = True
                predictor = harness.predict
            else:
                pm: PromptMode = "raw" if prompt_mode == "raw" else "fair"
                adp = build_adapter(
                    adapter, model_id=model, prompt_mode=pm, base_url=base_url, effort=effort
                )
                resolved_mt = method_type or (
                    "open_harness" if adapter == "python" else PROMPT_MODE_TO_METHOD_TYPE[pm]
                )
                resolved_name = resolved_name or f"{model} ({METHOD_TYPE_LABELS[resolved_mt]})"
                open_harness = adapter != "python"
                predictor = adp.predict
                batch_fn = getattr(adp, "predict_batch", None)

            forecasts, cf_forecasts = run_resumable_batched_eval(
                corpus=corpus,
                tracks=tracks,
                horizons=horizons,
                checkpoint_path=ckpt_path,
                predict_single=predictor,
                predict_batch=batch_fn,
                batch_size=eff_batch,
                concurrency=eff_conc,
                include_cf=not skip_cf,
                resume=resume,
                progress_cb=_on_progress,
            )

    author_tuple = tuple(a.strip() for a in authors.split(",") if a.strip()) or ("anonymous",)
    mode: EvalMode = "replay"
    meta = SubmissionMetadata(
        submission_id=submission_id,
        name=resolved_name or submission_id,
        category=METHOD_TYPE_CATEGORY[resolved_mt],
        method_type=resolved_mt,
        method_label=METHOD_TYPE_LABELS[resolved_mt],
        verification_status="reproducible_open" if open_harness else "self_reported",
        mode=mode,
        dataset_version=corpus.manifest.dataset_version,
        dataset_sha256=corpus.manifest.dataset_sha256,
        provider=provider_str,
        model_id=model_str,
        open_weights=open_weights,
        open_harness=open_harness,
        authors=author_tuple,
        repo_or_url=repo_url,
        created_utc=datetime.now(tz=UTC),
    )

    scorecard = score_submission(
        metadata=meta,
        corpus=corpus,
        forecasts_by_packet_id=forecasts,
        cf_forecasts_by_case_id=cf_forecasts,
        n_boot=n_boot,
    )
    save_submission(
        out_dir=out,
        scorecard=scorecard,
        forecasts_by_packet_id=forecasts,
        cf_forecasts_by_case_id=cf_forecasts,
    )
    console.print(
        f"[green]✓ Evaluated `{meta.name}` [{meta.method_label}] → "
        f"Index={scorecard.composite_regime_index:.2f} | "
        f"Floor={scorecard.worst_track_index:.2f} | "
        f"BSS={scorecard.mean_bss:+.4f} | Saved to {out}[/green]"
    )


@app.command()
def verify(
    submission_dirs: Annotated[
        list[Path], typer.Argument(help="Submission directories to verify.")
    ],
    dataset: Annotated[Path, typer.Option(help="Sealed dataset directory.")] = Path(
        "datasets/replay-v1"
    ),
    n_boot: Annotated[int, typer.Option(help="Block-bootstrap resamples.")] = 1000,
) -> None:
    """Recompute scores from raw ledgers and verify checksums + Gate A + method labels."""
    corpus = load_sealed_corpus(dataset, verify_hashes=True)
    table = Table(title="Submission Verification Results")
    table.add_column("Submission ID")
    table.add_column("Type")
    table.add_column("Category")
    table.add_column("Regime Index", justify="right")
    table.add_column("Floor", justify="right")
    table.add_column("BSS", justify="right")
    table.add_column("Gate A", justify="right")
    table.add_column("Status")

    for sdir in submission_dirs:
        sc = load_and_verify_submission(sdir, corpus=corpus, n_boot=n_boot)
        table.add_row(
            sc.metadata.submission_id,
            sc.metadata.method_label,
            sc.metadata.category,
            f"{sc.composite_regime_index:.2f}",
            f"{sc.worst_track_index:.2f}",
            f"{sc.mean_bss:+.4f}",
            f"{sc.gate_a_pass_rate * 100:.1f}%",
            "VERIFIED",
        )
    console.print(table)


@leaderboard_app.command("build")
def leaderboard_build_cmd(
    submissions: Annotated[Path, typer.Option(help="Root submissions directory.")] = Path(
        "submissions"
    ),
    dataset: Annotated[Path, typer.Option(help="Sealed dataset directory.")] = Path(
        "datasets/replay-v1"
    ),
    out_json: Annotated[Path, typer.Option(help="Output leaderboard JSON path.")] = Path(
        "site/data/leaderboard.json"
    ),
    out_md: Annotated[Path, typer.Option(help="Output Markdown leaderboard path.")] = Path(
        "LEADERBOARD.md"
    ),
    live_summary: Annotated[
        Path | None, typer.Option(help="Optional live_summary.json path.")
    ] = Path("datasets/live/live_summary.json"),
) -> None:
    """Verify all submissions and build `leaderboard.json` + `LEADERBOARD.md`."""
    payload = build_leaderboard_artifacts(
        submissions_dir=submissions,
        corpus_dir=dataset,
        out_json=out_json,
        out_md=out_md,
        live_summary_path=live_summary,
    )
    entries = payload["entries"]
    n_entries = len(entries) if isinstance(entries, list) else 0
    console.print(
        f"[green]✓ Built leaderboard ({n_entries} verified entries) → {out_json}, {out_md}[/green]"
    )


@live_app.command("snapshot")
def live_snapshot_cmd(
    live_dir: Annotated[Path, typer.Option(help="Live ledger directory.")] = Path("datasets/live"),
    cache_dir: Annotated[Path, typer.Option(help="HTTP response cache dir.")] = Path(
        ".cache/regimebench"
    ),
    tracks: Annotated[
        str,
        typer.Option(
            help="all | crypto-24x7 | tokenized-stocks | commodities-fx (or comma-separated)"
        ),
    ] = "all",
    horizons: Annotated[
        str,
        typer.Option(help="auto | all | both | micro | 1h | 4h | 24h (or comma-separated)"),
    ] = "auto",
) -> None:
    """Snapshot the latest closed 1h/4h UTC boundaries across live tracks & horizons."""
    parsed_tracks = _parse_tracks(tracks, default_tracks=ALL_TRACK_IDS)
    parsed_horizons = _parse_horizons(horizons, default_horizons=("1h", "4h", "24h"))
    recs = run_live_snapshot(
        live_dir=live_dir,
        cache_dir=cache_dir,
        tracks=parsed_tracks,
        horizons=parsed_horizons,
    )
    console.print(f"[green]✓ Emitted {len(recs)} live snapshot packet(s) into {live_dir}[/green]")


@live_app.command("settle")
def live_settle_cmd(
    live_dir: Annotated[Path, typer.Option(help="Live ledger directory.")] = Path("datasets/live"),
    cache_dir: Annotated[Path, typer.Option(help="HTTP response cache dir.")] = Path(
        ".cache/regimebench"
    ),
) -> None:
    """Settle completed live horizons and update `live_summary.json`."""
    settled = run_live_settlement(live_dir=live_dir, cache_dir=cache_dir)
    console.print(f"[green]✓ Settled {len(settled)} completed live window(s) in {live_dir}[/green]")
