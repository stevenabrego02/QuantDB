"""Parameter search spaces.

Matches the strategy-library contract: each strategy exposes
``param_space()`` -> {name: {default, low, high, kind, choices, log_scale,
description, step?}} with kind in "float" | "int" | "bool" | "choice".
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping

import numpy as np


@dataclass(frozen=True)
class Param:
    name: str
    kind: str = "float"  # float | int | bool | choice
    low: float | None = None
    high: float | None = None
    default: Any = None
    choices: tuple = ()
    log_scale: bool = False
    step: float | None = None
    description: str = ""

    def __post_init__(self):
        if self.kind not in ("float", "int", "bool", "choice"):
            raise ValueError(f"{self.name}: unknown kind {self.kind!r}")
        if self.kind in ("float", "int") and (self.low is None or self.high is None):
            raise ValueError(f"{self.name}: numeric params need low and high")
        if self.kind == "choice" and not self.choices:
            raise ValueError(f"{self.name}: choice params need choices")

    # -- sampling -------------------------------------------------------
    def sample(self, rng: np.random.Generator) -> Any:
        if self.kind == "bool":
            return bool(rng.integers(0, 2))
        if self.kind == "choice":
            return self.choices[int(rng.integers(0, len(self.choices)))]
        lo, hi = float(self.low), float(self.high)
        if self.log_scale and lo > 0:
            x = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        else:
            x = rng.uniform(lo, hi)
        return self._snap(x)

    def grid(self, n: int = 5) -> list:
        if self.kind == "bool":
            return [False, True]
        if self.kind == "choice":
            return list(self.choices)
        lo, hi = float(self.low), float(self.high)
        if self.kind == "int":
            step = int(self.step or 1)
            vals = list(range(int(lo), int(hi) + 1, step))
            if len(vals) > n:  # thin out evenly, keep endpoints
                idx = np.unique(np.round(np.linspace(0, len(vals) - 1, n)).astype(int))
                vals = [vals[i] for i in idx]
            return vals
        if self.step:
            vals = list(np.arange(lo, hi + 1e-12, self.step))
            if len(vals) <= n:
                return [self._snap(v) for v in vals]
        if self.log_scale and lo > 0:
            vals = np.geomspace(lo, hi, n)
        else:
            vals = np.linspace(lo, hi, n)
        return sorted({self._snap(v) for v in vals})

    def neighbors(self, value: Any, frac: float = 0.1) -> list:
        """Values near ``value`` (for parameter-stability checks)."""
        if self.kind in ("bool", "choice"):
            return [value]
        span = (float(self.high) - float(self.low)) * frac
        out = []
        for d in (-span, span):
            v = min(max(value + d, float(self.low)), float(self.high))
            out.append(self._snap(v))
        return [v for v in out if v != value] or [value]

    def _snap(self, x: float):
        if self.kind == "int":
            step = int(self.step or 1)
            lo = int(self.low)
            return int(lo + round((x - lo) / step) * step)
        if self.step:
            lo = float(self.low)
            x = lo + round((x - lo) / self.step) * self.step
        return float(round(x, 10))

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> "Param":
        return cls(
            name=name,
            kind=d.get("kind", "float"),
            low=d.get("low"),
            high=d.get("high"),
            default=d.get("default"),
            choices=tuple(d.get("choices") or ()),
            log_scale=bool(d.get("log_scale", False)),
            step=d.get("step"),
            description=d.get("description", ""),
        )


@dataclass
class SearchSpace:
    params: dict[str, Param] = field(default_factory=dict)

    @classmethod
    def from_strategy(cls, strategy_cls, only: list[str] | None = None) -> "SearchSpace":
        """Build from a library strategy's ``param_space()``."""
        raw = strategy_cls.param_space()
        return cls.from_dict(raw, only=only)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Mapping[str, Any]], only: list[str] | None = None) -> "SearchSpace":
        # library strategies mark settings like symbol/cash as tunable=False
        ps = {k: Param.from_dict(k, v) for k, v in raw.items()
              if (only is None or k in only) and v.get("tunable", True)}
        return cls(ps)

    def defaults(self) -> dict:
        return {k: p.default for k, p in self.params.items() if p.default is not None}

    def sample(self, rng: np.random.Generator) -> dict:
        return {k: p.sample(rng) for k, p in self.params.items()}

    def grid(self, points_per_dim: int = 5) -> Iterator[dict]:
        names = list(self.params)
        axes = [self.params[k].grid(points_per_dim) for k in names]
        for combo in itertools.product(*axes):
            yield dict(zip(names, combo))

    def grid_size(self, points_per_dim: int = 5) -> int:
        return int(np.prod([len(p.grid(points_per_dim)) for p in self.params.values()])) if self.params else 0

    def __len__(self):
        return len(self.params)
