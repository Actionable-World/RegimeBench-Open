"""Model, local CLI, spaced-batch, and custom callable adapters for `RegimeBench-Open`."""

from regimebench.adapters.batching import (
    BatchItem,
    CheckpointStore,
    assert_batches_non_overlapping,
    build_spaced_batches,
    run_resumable_batched_eval,
)
from regimebench.adapters.cli_adapters import ClaudeCLIAdapter, CodexCLIAdapter
from regimebench.adapters.llm import (
    HTTPForecastAdapter,
    PromptMode,
    PythonCallableAdapter,
    RateLimitError,
    build_adapter,
)

__all__ = [
    "BatchItem",
    "CheckpointStore",
    "ClaudeCLIAdapter",
    "CodexCLIAdapter",
    "HTTPForecastAdapter",
    "PromptMode",
    "PythonCallableAdapter",
    "RateLimitError",
    "assert_batches_non_overlapping",
    "build_adapter",
    "build_spaced_batches",
    "run_resumable_batched_eval",
]
