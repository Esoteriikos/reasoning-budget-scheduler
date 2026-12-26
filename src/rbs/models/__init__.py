"""The model interface the runner needs, and its vLLM client."""

from __future__ import annotations

from typing import Any, Protocol

from rbs.core import Generation, Item, Rating, Request
from rbs.models.vllm import VLLMModel

__all__ = ["Model", "VLLMModel"]


class Model(Protocol):
    name: str

    def config(self) -> dict[str, Any]:
        """Settings that change the output, stored with every run."""
        ...

    def generate(self, request: Request) -> Generation: ...

    def estimate_difficulty(self, item: Item) -> Rating: ...
