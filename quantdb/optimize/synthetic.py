"""Synthetic market and toy vectorized sleeves.

For tests, demos and RL smoke runs while real DoltHub data and the engine
are wired up. The market has calm and stressed regimes, jumps, and an
implied vol that usually sits above realized vol (the volatility risk
premium) but lags it in stress, which is the trade-off a short-vol book faces.
These sleeves are toys: they are NOT option backtests, only P&L proxies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_market(start="2015-01-01", end="2024-12-31", seed: int = 7, s0: float = 300.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)
    stress = np.zeros(n, bool)
    p_enter, p_exit = 0.01, 0.06
    for t in range(1, n):
        stress[t] = (rng.random() < p_enter) if not stress[t - 1] else (rng.random() > p_exit)
    vol = np.where(stress, 0.38, 0.13)
    mu = np.where(stress, -0.15, 0.09)
    jumps = (rng.random(n) < np.where(stress, 0.03, 0.004)) * rng.normal(-0.04, 0.02, n)
    r = mu / 252 + vol / np.sqrt(252) * rng.standard_normal(n) + jumps
    close = s0 * np.exp(np.cumsum(r))
    rv21 = pd.Series(r, idx).rolling(21, min_periods=5).std().bfill().values * np.sqrt(252)
    vrp = np.where(stress, -0.02, 0.035)  # IV premium over realized; negative while stress builds
    iv = np.clip(0.6 * rv21 + 0.4 * vol + vrp + rng.normal(0, 0.01, n), 0.06, 1.5)
    return pd.DataFrame({"close": close, "ret": r, "iv": iv, "stress": stress}, index=idx)


def _window(df, start, end):
    return df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]


def _costs(pos: np.ndarray, bps: float) -> np.ndarray:
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return turnover * bps / 1e4


def iv_rank(iv: pd.Series, lookback: int = 252) -> pd.Series:
    lo = iv.rolling(lookback, min_periods=20).min()
    hi = iv.rolling(lookback, min_periods=20).max()
    return ((iv - lo) / (hi - lo).replace(0, np.nan)).fillna(0.5)


def short_vol_sleeve(mkt: pd.DataFrame, params: dict, start=None, end=None, cost_bps: float = 15.0) -> pd.Series:
    """Delta-hedged short-straddle proxy: earns (IV^2 - realized^2), sized by vega.
    params: iv_rank_min (0..1), size (0..2), rv_stop (realized-vol exit, e.g. 0.3)."""
    ivr = iv_rank(mkt["iv"])
    rv5 = mkt["ret"].rolling(5, min_periods=2).std().fillna(0) * np.sqrt(252)
    on = ((ivr >= params.get("iv_rank_min", 0.3)) & (rv5 < params.get("rv_stop", 0.35))).astype(float)
    pos = on.shift(1).fillna(0).values * params.get("size", 1.0)  # decide at t-1 close
    pnl = 6.0 * (mkt["iv"].shift(1).bfill() ** 2 / 252 - mkt["ret"] ** 2) / mkt["iv"].shift(1).bfill()
    r = pd.Series(pos * pnl.values - _costs(pos, cost_bps), mkt.index)
    return _window(r, start or r.index[0], end or r.index[-1])


def trend_sleeve(mkt: pd.DataFrame, params: dict, start=None, end=None, cost_bps: float = 5.0) -> pd.Series:
    """Long/flat (or long/short) moving-average trend on the underlying.
    params: fast (int), slow (int), allow_short (bool)."""
    c = mkt["close"]
    f, s = int(params.get("fast", 20)), int(params.get("slow", 100))
    if f >= s:
        f, s = s, f + 1 if f == s else f
    sig = (c.rolling(f).mean() > c.rolling(s).mean()).astype(float)
    if params.get("allow_short", False):
        sig = sig * 2 - 1
    pos = sig.shift(1).fillna(0).values
    r = pd.Series(pos * mkt["ret"].values - _costs(pos, cost_bps), mkt.index)
    return _window(r, start or r.index[0], end or r.index[-1])


def tail_hedge_sleeve(mkt: pd.DataFrame, params: dict, start=None, end=None, cost_bps: float = 20.0) -> pd.Series:
    """Long-vol proxy: the mirror of short vol, bought when IV is cheap."""
    ivr = iv_rank(mkt["iv"])
    on = (ivr <= params.get("iv_rank_max", 0.3)).astype(float)
    pos = on.shift(1).fillna(0).values * params.get("size", 0.5)
    pnl = -6.0 * (mkt["iv"].shift(1).bfill() ** 2 / 252 - mkt["ret"] ** 2) / mkt["iv"].shift(1).bfill()
    r = pd.Series(pos * pnl.values - _costs(pos, cost_bps), mkt.index)
    return _window(r, start or r.index[0], end or r.index[-1])


def buy_hold_sleeve(mkt: pd.DataFrame, params: dict | None = None, start=None, end=None) -> pd.Series:
    return _window(mkt["ret"], start or mkt.index[0], end or mkt.index[-1])


SHORT_VOL_SPACE = {
    "iv_rank_min": {"kind": "float", "low": 0.0, "high": 0.9, "default": 0.3},
    "size": {"kind": "float", "low": 0.25, "high": 2.0, "default": 1.0},
    "rv_stop": {"kind": "float", "low": 0.15, "high": 0.6, "default": 0.35},
}
TREND_SPACE = {
    "fast": {"kind": "int", "low": 5, "high": 60, "default": 20, "step": 5},
    "slow": {"kind": "int", "low": 50, "high": 250, "default": 100, "step": 25},
    "allow_short": {"kind": "bool", "default": False},
}
