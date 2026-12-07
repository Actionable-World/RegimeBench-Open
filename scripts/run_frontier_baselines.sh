#!/usr/bin/env bash
# Template script to benchmark Frontier & Open-Weight LLMs against RegimeBench-Open Replay-v1.
# Export your desired API keys before running (e.g. OPENROUTER_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

AUTHORS="${REGIMEBENCH_SUBMITTER:-wenqingyu,Sean}"

if [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id claude_sonnet_fair --adapter anthropic --model claude-sonnet-4-20250514 --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/claude_sonnet_fair
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id claude_sonnet_raw --adapter anthropic --model claude-sonnet-4-20250514 --prompt-mode raw --authors "$AUTHORS" --out submissions/frontier/claude_sonnet_raw
fi

if [[ -n "${GEMINI_API_KEY:-}" ]]; then
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id gemini_25_pro_fair --adapter google --model gemini-2.5-pro --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/gemini_25_pro_fair
fi

if [[ -n "${OPENAI_API_KEY:-}" ]]; then
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id gpt5_fair --adapter openai --model gpt-5 --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/gpt5_fair
fi

if [[ -n "${OPENROUTER_API_KEY:-}" ]]; then
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id deepseek_r1_fair --adapter openrouter --model deepseek/deepseek-r1 --prompt-mode fair --authors "$AUTHORS" --out submissions/frontier/deepseek_r1_fair
  uv run regimebench eval --dataset datasets/replay-v1 --submission-id starter_harness_sonnet --adapter openrouter --model anthropic/claude-sonnet-4 --prompt-mode starter-harness --authors "$AUTHORS" --out submissions/frontier/starter_harness_sonnet
fi

uv run regimebench verify submissions/*/*
uv run regimebench leaderboard build --submissions submissions --dataset datasets/replay-v1 --out-json site/data/leaderboard.json --out-md LEADERBOARD.md
