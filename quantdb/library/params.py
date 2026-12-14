"""Tunable parameter declarations for library strategies.

Every library strategy declares ``PARAMS: dict[str, Param]``. Optimizers (grid,
Bayesian, RL) read :meth:`Tunable.param_space` and build candidates with
:meth:`Tunable.with_params`, which returns a subclass the engine can instantiate
with no arguments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class Param:
    default: Any
    low: float | None = None
    high: float | None = None
    kind: str = "float"  # float | int | bool | choice | str
    choices: Sequence[Any] | None = None
    log_scale: bool = False
    step: float | None = None
    description: str = ""
    tunable: bool = True  # False for identity params such as the ticker

    def validate(self, name: str, value: Any) -> Any:
        if self.kind == "int":
            value = int(round(float(value)))
        elif self.kind == "float":
            value = float(value)
        elif self.kind == "bool":
            value = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes")
        elif self.kind == "choice":
            if value not in (self.choices or ()):
                raise ValueError(f"{name}={value!r} not in {list(self.choices or ())}")
        if self.kind in ("int", "float"):
            if self.low is not None and value < self.low:
                raise ValueError(f"{name}={value} below low={self.low}")
            if self.high is not None and value > self.high:
                raise ValueError(f"{name}={value} above high={self.high}")
        return value

    def to_json(self) -> dict:
        d = {
            "default": _plain(self.default),
            "low": self.low,
            "high": self.high,
            "kind": self.kind,
            "choices": [_plain(c) for c in self.choices] if self.choices is not None else None,
            "log_scale": self.log_scale,
            "description": self.description,
            "tunable": self.tunable,
        }
        if self.step is not None:
            d["step"] = self.step
        return d


def _plain(v: Any) -> Any:
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    return v


class ParamValues:
    """Attribute access to resolved parameter values: ``self.p.put_delta``."""

    def __init__(self, values: dict[str, Any]):
        self.__dict__.update(values)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __repr__(self) -> str:
        return f"ParamValues({self.__dict__})"


class Tunable:
    PARAMS: dict[str, Param] = {}
    _OVERRIDES: dict[str, Any] = {}

    @classmethod
    def all_params(cls) -> dict[str, Param]:
        merged: dict[str, Param] = {}
        for klass in reversed(cls.__mro__):
            merged.update(getattr(klass, "PARAMS", {}) or {})
        return merged

    @classmethod
    def param_space(cls, tunable_only: bool = False) -> dict[str, dict]:
        return {
            k: p.to_json()
            for k, p in cls.all_params().items()
            if p.tunable or not tunable_only
        }

    @classmethod
    def with_params(cls, **overrides: Any) -> type:
        params = cls.all_params()
        unknown = set(overrides) - set(params)
        if unknown:
            raise KeyError(f"{cls.__name__} has no params {sorted(unknown)}")
        checked = {k: params[k].validate(k, v) for k, v in overrides.items()}
        merged = {**cls._OVERRIDES, **checked}
        return type(cls.__name__, (cls,), {"_OVERRIDES": merged, "__module__": cls.__module__})

    def resolve_params(self) -> ParamValues:
        params = self.all_params()
        values = {k: p.default for k, p in params.items()}
        values.update(self._OVERRIDES)
        # Engine-level parameters (QuantConnect-style get_parameter), if offered.
        getter = getattr(self, "get_parameter", None)
        if callable(getter):
            for k, p in params.items():
                try:
                    raw = getter(k, None)
                except TypeError:
                    try:
                        raw = getter(k)
                    except Exception:
                        raw = None
                except Exception:
                    raw = None
                if raw is not None and k not in self._OVERRIDES:
                    values[k] = p.validate(k, raw)
        return ParamValues(values)
