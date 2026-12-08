#!/usr/bin/env bash
# Template script to benchmark Frontier & Open-Weight LLMs against RegimeBench-Open Replay-v1.
# Export your desired API keys or local MLX endpoint before running:
#   OPENROUTER_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, MLX_HOST, MLX_MODEL
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

AUTHORS="${REGIMEBENCH_SUBMITTER:-Thomas,Sean}"

if [[ -n "${GEMINI_API_KEY:-}" ]]; then
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id gemini_25_pro_fair --adapter google --model gemini-2.5-pro --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/gemini_25_pro_fair
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id gemini_25_flash_fair --adapter google --model gemini-2.5-flash --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/gemini_25_flash_fair
fi

if [[ -n "${OPENROUTER_API_KEY:-}" ]]; then
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id deepseek_v3_fair --adapter openrouter --model deepseek/deepseek-chat --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/deepseek_v3_fair
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id deepseek_r1_fair --adapter openrouter --model deepseek/deepseek-r1 --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/deepseek_r1_fair
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id qwen_3_fair --adapter openrouter --model qwen/qwen3-235b-a22b --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/qwen_3_fair
fi

if [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id claude_sonnet_fair --adapter anthropic --model claude-sonnet-4-20250514 --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/claude_sonnet_fair
fi

if [[ -n "${OPENAI_API_KEY:-}" ]]; then
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id gpt5_fair --adapter openai --model gpt-5 --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/gpt5_fair
fi

if [[ -n "${MLX_MODEL:-}" ]]; then
  MLX_SUB_ID="${MLX_SUB_ID:-mlx_local_fair}"
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id "$MLX_SUB_ID" --adapter mlx --model "$MLX_MODEL" --prompt-mode fair --method-type fair_prompt_model --authors "$AUTHORS" --out "submissions/frontier/$MLX_SUB_ID"
fi

uv run regimebench verify --dataset datasets/replay-v1 submissions/baselines/* submissions/frontier/*
uv run regimebench leaderboard build --submissions submissions --dataset datasets/replay-v1 --out-json site/data/leaderboard.json --out-md LEADERBOARD.md --live-summary datasets/live/live_summary.json
