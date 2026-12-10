# Submitting to RegimeBench-Open

All leaderboard entries belong to one of two leaderboard divisions and must declare an explicit **`method_type`** so apples-to-apples comparisons remain clear:

| `method_type` | Public Label Badge | Division (`category`) | Typical System |
|---|---|---|---|
| `non_llm_baseline` | `Non-LLM Baseline` | `models_ml` | Climatology, Session-Climatology, EWMA-Markov, HMM |
| `non_llm_algorithm` | `Non-LLM Algorithm` | `models_ml` | Walk-Forward LightGBM, HistGBM, CatBoost, Time-Series ML |
| `zero_shot_model` | `Zero-Shot Model` | `models_ml` | Raw frontier or open LLM (`--prompt-mode raw`) |
| `fair_prompt_model` | `Fair-Prompt LLM` | `models_ml` | Single-pass LLM using the standardized open rubric (`--prompt-mode fair`) |
| `fine_tuned_model` | `Fine-Tuned / Distilled Model` | `models_ml` | LoRA / SFT / DPO / distilled local model weights |
| `open_harness` | `Open Agent Harness` | `agent_harness` | Multi-stage agentic/deliberation scaffold with open source code & prompts |
| `closed_harness` | `Proprietary Harness` | `agent_harness` | Closed-source scaffold verified via auditable prediction traces or `Live-Commit` |

---

## Step 1: Evaluate Your Model or Custom Agent Locally

### Using an LLM Provider (OpenRouter / Anthropic / OpenAI / Google / Ollama)
```bash
export OPENROUTER_API_KEY="sk-or-..."

uv run regimebench eval \
  --dataset datasets/replay-v1 \
  --submission-id my_model_fair \
  --adapter openrouter \
  --model anthropic/claude-sonnet-4 \
  --prompt-mode fair \
  --authors "YourName" \
  --out submissions/community/my_model_fair
```

### Using Local Apple Silicon MLX (`mlx_lm.server` / `vllm-mlx`) or Ollama
Any local OpenAI-compatible Apple Silicon inference server works out of the box without cloud API keys (`MLX_HOST` defaults to `http://127.0.0.1:8080`, `OLLAMA_HOST` defaults to `http://127.0.0.1:11434`):
```bash
uv run regimebench eval \
  --dataset datasets/replay-v1 \
  --submission-id my_mlx_student \
  --adapter mlx \
  --base-url http://127.0.0.1:8080/v1/chat/completions \
  --model <model> \
  --prompt-mode hybrid-harness \
  --authors "YourName" \
  --out submissions/community/my_mlx_student
```

### Using Your Own Python Callable or Custom Algorithm
Implement `predict(packet: MarketPacket) -> RegimeForecast | dict` in `my_pkg/agent.py` and run:
```bash
uv run regimebench eval \
  --dataset datasets/replay-v1 \
  --submission-id my_custom_agent \
  --adapter python \
  --model my_pkg.agent:predict \
  --method-type open_harness \
  --authors "YourName" \
  --out submissions/community/my_custom_agent
```

---

## Step 2: Independent Local Verification
```bash
uv run regimebench verify submissions/community/my_custom_agent
```
`verify` checks:
- Exact SHA-256 dataset manifest match (`dataset_sha256`)
- Valid `method_type` ↔ `category` ↔ `method_label` schema alignment
- Gate A process integrity (valid `[sig:<id>]` citations, latency, non-trivial skeptic rebuttal)
- Exact match between committed `scorecard.json` and freshly recomputed metrics from `predictions.jsonl` & `cf_predictions.jsonl`

## Step 3: Open a Pull Request
Commit `submissions/community/<your_submission_id>/{metadata.json,scorecard.json,predictions.jsonl,cf_predictions.jsonl}` and open a Pull Request. `.github/workflows/verify-submission.yml` automatically re-runs full verification before merge.
