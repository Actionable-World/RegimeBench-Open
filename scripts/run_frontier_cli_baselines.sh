#!/usr/bin/env bash
# Evaluate frontier models on RegimeBench-Open Replay-v1 via local authenticated CLIs
# (`claude` Code CLI and `codex` CLI) with spaced batches and atomic checkpoints.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

AUTHORS="${REGIMEBENCH_SUBMITTER:-Thomas,Sean}"

if command -v claude >/dev/null 2>&1; then
  uv run regimebench eval \
    --dataset datasets/replay-v1 \
    --submission-id claude_sonnet_5_5_fair \
    --name "Claude Sonnet 5.5 (Fair-Prompt)" \
    --adapter claude-cli \
    --model sonnet \
    --prompt-mode fair \
    --method-type fair_prompt_model \
    --batch-size 10 \
    --concurrency 4 \
    --authors "$AUTHORS" \
    --out submissions/frontier/claude_sonnet_5_5_fair

  uv run regimebench eval \
    --dataset datasets/replay-v1 \
    --submission-id claude_opus_5_5_fair \
    --name "Claude Opus 5.5 (Fair-Prompt)" \
    --adapter claude-cli \
    --model opus \
    --prompt-mode fair \
    --method-type fair_prompt_model \
    --batch-size 10 \
    --concurrency 3 \
    --authors "$AUTHORS" \
    --out submissions/frontier/claude_opus_5_5_fair

  if [ "${RUN_ZERO_SHOT_ABLATION:-0}" = "1" ]; then
    uv run regimebench eval \
      --dataset datasets/replay-v1 \
      --submission-id claude_sonnet_5_5_zero_shot \
      --name "Claude Sonnet 5.5 (Zero-Shot)" \
      --adapter claude-cli \
      --model sonnet \
      --prompt-mode raw \
      --method-type zero_shot_model \
      --batch-size 10 \
      --concurrency 4 \
      --authors "$AUTHORS" \
      --out submissions/frontier/claude_sonnet_5_5_zero_shot
  fi
fi

if command -v codex >/dev/null 2>&1; then
  uv run regimebench eval \
    --dataset datasets/replay-v1 \
    --submission-id codex_gpt_6_luna_fair \
    --name "Codex GPT-6 Luna (Fair-Prompt)" \
    --adapter codex-cli \
    --model gpt-6-luna \
    --prompt-mode fair \
    --method-type fair_prompt_model \
    --batch-size 10 \
    --concurrency 3 \
    --authors "$AUTHORS" \
    --out submissions/frontier/codex_gpt_6_luna_fair
fi

uv run regimebench verify submissions/baselines/* submissions/frontier/*
uv run regimebench leaderboard build --submissions submissions --dataset datasets/replay-v1 --out-json site/data/leaderboard.json --out-md LEADERBOARD.md
