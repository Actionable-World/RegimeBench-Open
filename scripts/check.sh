#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/4] Checking formatting (ruff format --check)..."
uv run ruff format --check .

echo "[2/4] Running linter (ruff check)..."
uv run ruff check .

echo "[3/4] Running strict type checker (mypy src)..."
uv run mypy src

echo "[4/4] Running unit, causality, IP-hygiene & end-to-end tests (pytest)..."
uv run pytest -q

echo "All checks passed!"
