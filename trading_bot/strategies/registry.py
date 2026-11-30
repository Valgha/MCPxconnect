"""Name -> strategy class. Register new strategies here."""

from __future__ import annotations

from typing import Any

from .base import Strategy
from .ema_crossover import EmaCrossover

_REGISTRY: dict[str, type[Strategy]] = {
    EmaCrossover.name: EmaCrossover,
}


def available_strategies() -> list[str]:
    return sorted(_REGISTRY)


def create_strategy(name: str, params: dict[str, Any] | None = None) -> Strategy:
    try:
        cls = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown strategy {name!r}; available: {available_strategies()}") from None
    return cls(**(params or {}))
