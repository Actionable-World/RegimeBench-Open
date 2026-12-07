# Contributing to RegimeBench-Open

Thank you for helping improve open, contamination-free market regime evaluation!

## Ways to Contribute
1. **Submit a model, ML baseline, or open harness** via `submissions/community/<id>/` (see [`docs/submissions.md`](docs/submissions.md)).
2. **Add new public tracks** implementing `TrackSpec` (`us-equities-rth`, `cross-asset`, `commodities-fx`).
3. **Improve public adapters or counterfactual probes** while preserving zero-leakage guarantees.

## Development Workflow
```bash
uv sync --extra dev
bash scripts/check.sh
```
Every PR must pass:
- `ruff format --check .` & `ruff check .`
- `mypy src` (`strict = true`)
- `pytest` (taxonomy causality, de-identification leakage checks, scoring invariants, submission verification)
