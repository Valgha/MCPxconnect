"""Name -> strategy class. Register new strategies here."""

from __future__ import annotations

import importlib
from typing import Any

from .base import Strategy
from .ema_crossover import EmaCrossover

_REGISTRY: dict[str, type[Strategy]] = {
    EmaCrossover.name: EmaCrossover,
}

# Imported on first use: scalp_candidate depends on trading_bot.scalp/research, which import
# this registry, so importing it eagerly would be circular.
_LAZY: dict[str, tuple[str, str]] = {
    "scalp_candidate": ("trading_bot.strategies.scalp_candidate", "ScalpCandidate"),
    "learning_day": ("trading_bot.strategies.learning_day", "LearningDay"),
}


def available_strategies() -> list[str]:
    return sorted(set(_REGISTRY) | set(_LAZY))


def _resolve(name: str) -> type[Strategy]:
    if name in _REGISTRY:
        return _REGISTRY[name]
    if name in _LAZY:
        module, attr = _LAZY[name]
        cls = getattr(importlib.import_module(module), attr)
        _REGISTRY[name] = cls
        return cls
    raise ValueError(f"Unknown strategy {name!r}; available: {available_strategies()}")


def create_strategy(name: str, params: dict[str, Any] | None = None) -> Strategy:
    return _resolve(name)(**(params or {}))
