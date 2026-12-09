"""Load a forward-test strategy set (config/forward_test.yaml) into StrategySpecs."""

from __future__ import annotations

from pathlib import Path

import yaml

from ..config import ROOT, ConfigError, RiskConfig
from ..strategies.registry import create_strategy
from .live_runner import StrategySpec

DEFAULT_SET = ROOT / "config" / "forward_test.yaml"


def load_strategy_set(path: str | Path | None = None) -> list[StrategySpec]:
    p = Path(path) if path else DEFAULT_SET
    if not p.exists():
        raise ConfigError(f"Strategy set not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    defaults = data.get("defaults") or {}
    d_params = dict(defaults.get("params") or {})
    d_risk = dict(defaults.get("risk") or {})
    specs: list[StrategySpec] = []
    for i, item in enumerate(data.get("strategies") or []):
        sid = str(item.get("id") or f"strategy_{i + 1}")
        name = str(item.get("strategy") or "scalp_candidate")
        params = dict(item.get("params") or {})
        try:
            cls_params = create_strategy(name).default_params    # which defaults apply
        except ValueError as exc:
            raise ConfigError(f"{sid}: {exc}") from exc
        merged = {k: v for k, v in d_params.items() if k in cls_params}
        merged.update(params)
        risk = {**d_risk, **(item.get("risk") or {})}
        try:
            create_strategy(name, merged)                         # validate params
            RiskConfig(**risk)                                    # validate risk keys
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"{sid}: {exc}") from exc
        capital = item.get("capital", defaults.get("capital"))
        specs.append(StrategySpec(sid, name, merged, float(capital) if capital else None,
                                  risk, str(item.get("note") or "")))
    if not specs:
        raise ConfigError(f"{p}: no strategies listed")
    if len({s.id for s in specs}) != len(specs):
        raise ConfigError(f"{p}: strategy ids must be unique")
    return specs
