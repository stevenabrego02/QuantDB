"""Volatility and macro regime indicators.

Inputs are daily series stored as ``regime.*`` / ``macro.*`` signals (see ``series_signals``):

    regime.vix, regime.vix3m, regime.vix9d, regime.vvix   CBOE closes (cdn.cboe.com CSVs, free)
    macro.hy_oas      ICE BofA US High Yield OAS (FRED BAMLH0A0HYM2), credit stress
    macro.t10y2y      10y-2y Treasury spread (FRED T10Y2Y), curve shape
    macro.epu         Economic Policy Uncertainty, daily newspaper index (FRED USEPUINDXD)
    macro.gpr         Geopolitical Risk index, daily (Caldara & Iacoviello)

Point-in-time timing (GUESSES, conservative on purpose):
- CBOE index closes are final at ~16:15 ET, after the engine's 16:00 decision, so by default a
  day's VIX close is first usable at the *next* day's decision. Use ``available=time(16, 0)``
  if you decide after the close.
- FRED daily series are published the next business day (``lag_days=1``).
- EPU and GPR are built from that day's newspapers and posted with a delay (``lag_days=1``-``7``).
"""
from __future__ import annotations

from datetime import datetime, time, timedelta
from typing import Iterable

from .store import MARKET, Signal

DEFAULT_AVAILABILITY = {
    # name: (time of day it is available, extra calendar days of lag)
    "regime.vix": (time(16, 15), 0), "regime.vix3m": (time(16, 15), 0), "regime.vix9d": (time(16, 15), 0),
    "regime.vvix": (time(16, 15), 0), "macro.hy_oas": (time(9, 0), 1), "macro.t10y2y": (time(9, 0), 1),
    "macro.epu": (time(9, 0), 1), "macro.gpr": (time(9, 0), 7),
}


def series_signals(name: str, series, entity: str = MARKET, available: time | None = None,
                   lag_days: int | None = None, source: str = "") -> list[Signal]:
    """Turn a daily pandas Series (index = observation date) into point-in-time signals."""
    t_def, lag_def = DEFAULT_AVAILABILITY.get(name, (time(16, 15), 0))
    available = available or t_def
    lag = lag_def if lag_days is None else lag_days
    out = []
    for d, v in series.dropna().items():
        d = d.date() if hasattr(d, "date") else d
        ev = datetime.combine(d, time(16, 0))
        out.append(Signal(name, entity, ev, max(datetime.combine(d + timedelta(days=lag), available), ev),
                          float(v), source))
    return out


VIX_REGIMES = [(15.0, "calm"), (20.0, "normal"), (30.0, "elevated"), (float("inf"), "crisis")]  # GUESS cutoffs


def regime_features(known):
    """Backward-looking transforms of a point-in-time panel (columns named without the prefix:
    vix, vix3m, vix9d, vvix, hy_oas, t10y2y, epu, gpr; any may be missing). Returns a DataFrame."""
    import numpy as np
    import pandas as pd

    f = pd.DataFrame(index=known.index)
    if "vix" in known:
        v = known["vix"]
        f["vix"] = v
        f["vix_chg_5"] = v - v.shift(5)
        f["vix_z_63"] = (v - v.rolling(63, min_periods=20).mean()) / v.rolling(63, min_periods=20).std()
        f["vix_pctile_252"] = v.rolling(252, min_periods=60).rank(pct=True)
        f["vix_regime"] = np.searchsorted([c for c, _ in VIX_REGIMES[:-1]], v.values, side="right").astype(float)
        f.loc[v.isna(), "vix_regime"] = np.nan
        if "vix3m" in known:
            f["vix_term_ratio"] = v / known["vix3m"]  # > 1 = backwardation = near-term stress
            f["vix_backwardation"] = (f["vix_term_ratio"] > 1.0).astype(float)
        if "vix9d" in known:
            f["vix9d_ratio"] = known["vix9d"] / v  # > 1: the market prices an imminent event
    if "vvix" in known:
        f["vvix"] = known["vvix"]
    if "hy_oas" in known:
        f["hy_oas"] = known["hy_oas"]
        f["hy_oas_chg_21"] = known["hy_oas"] - known["hy_oas"].shift(21)
    if "t10y2y" in known:
        f["curve_10y2y"] = known["t10y2y"]
    for k in ("epu", "gpr"):
        if k in known:
            x = np.log(known[k].clip(lower=1e-6))
            f[f"{k}_z_252"] = (x - x.rolling(252, min_periods=60).mean()) / x.rolling(252, min_periods=60).std()
    return f


def regime_label(vix: float, term_ratio: float | None = None) -> str:
    label = next(name for cut, name in VIX_REGIMES if vix < cut)
    if term_ratio is not None and term_ratio > 1.0 and label in ("calm", "normal"):
        label = "elevated"  # backwardation overrides a low VIX level
    return label
