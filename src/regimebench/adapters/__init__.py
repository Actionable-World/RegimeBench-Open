"""Model and custom callable adapters for `RegimeBench-Open`."""

from regimebench.adapters.llm import (
    HTTPForecastAdapter,
    PromptMode,
    PythonCallableAdapter,
    build_adapter,
)

__all__ = [
    "HTTPForecastAdapter",
    "PromptMode",
    "PythonCallableAdapter",
    "build_adapter",
]
