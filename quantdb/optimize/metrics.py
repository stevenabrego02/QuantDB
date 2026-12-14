"""Performance metrics on daily return series, plus the Sharpe-ratio
statistics used by the overfitting guards (PSR, DSR).

References
- Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier" (PSR).
- Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio" (DSR).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats as st

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329


def to_returns(equity: pd.Series) -> pd.Series:
    equity = pd.Series(equity).astype(float)
    return equity.pct_change().dropna()


def total_return(r: pd.Series) -> float:
    return float(np.prod(1.0 + np.asarray(r)) - 1.0) if len(r) else 0.0


def cagr(r: pd.Series, periods: int = TRADING_DAYS) -> float:
    if len(r) == 0:
        return 0.0
    g = np.prod(1.0 + np.asarray(r))
    if g <= 0:
        return -1.0
    return float(g ** (periods / len(r)) - 1.0)


def sharpe(r: pd.Series, periods: int = TRADING_DAYS, rf: float = 0.0) -> float:
    """Annualized Sharpe. ``rf`` is an annual rate. Defaults to 0 so search
    scores are comparable across eras; the engine's own stats subtract its
    risk-free rate, so its Sharpe will read lower."""
    x = np.asarray(r, dtype=float) - rf / periods
    if len(x) < 2:
        return 0.0
    sd = x.std(ddof=1)
    return 0.0 if sd < 1e-12 else float(x.mean() / sd * math.sqrt(periods))


def sortino(r: pd.Series, periods: int = TRADING_DAYS) -> float:
    x = np.asarray(r, dtype=float)
    if len(x) < 2:
        return 0.0
    dd = np.sqrt(np.mean(np.minimum(x, 0.0) ** 2))
    return 0.0 if dd < 1e-12 else float(x.mean() / dd * math.sqrt(periods))


def max_drawdown(r: pd.Series) -> float:
    """Most negative peak-to-trough drop, as a negative fraction."""
    if len(r) == 0:
        return 0.0
    eq = np.cumprod(1.0 + np.asarray(r, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float(np.min(eq / peak - 1.0))


def calmar(r: pd.Series) -> float:
    mdd = abs(max_drawdown(r))
    return 0.0 if mdd < 1e-12 else cagr(r) / mdd


def cvar(r: pd.Series, alpha: float = 0.05) -> float:
    """Expected shortfall: mean of the worst ``alpha`` share of days."""
    x = np.sort(np.asarray(r, dtype=float))
    if len(x) == 0:
        return 0.0
    k = max(1, int(math.floor(alpha * len(x))))
    return float(x[:k].mean())


def log_growth(r: pd.Series, periods: int = TRADING_DAYS) -> float:
    """Annualized expected log growth: the quantity Kelly sizing maximizes."""
    x = np.asarray(r, dtype=float)
    if len(x) == 0:
        return 0.0
    if np.any(x <= -1.0):
        return -np.inf
    return float(np.mean(np.log1p(x)) * periods)


def probabilistic_sharpe(r: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true per-period SR > sr_benchmark), adjusting for skew and fat tails.
    ``sr_benchmark`` is per-period (not annualized)."""
    x = np.asarray(r, dtype=float)
    n = len(x)
    if n < 3 or x.std(ddof=1) < 1e-12:
        return 0.5
    sr = x.mean() / x.std(ddof=1)
    g3 = st.skew(x)
    g4 = st.kurtosis(x, fisher=False)
    denom = math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr**2))
    return float(st.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """Expected maximum per-period SR among ``n_trials`` unskilled trials."""
    if n_trials <= 1:
        return 0.0
    z1 = st.norm.ppf(1 - 1.0 / n_trials)
    z2 = st.norm.ppf(1 - 1.0 / (n_trials * math.e))
    return math.sqrt(max(var_sharpe, 0.0)) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def deflated_sharpe(r: pd.Series, n_trials: int, trial_sharpes: list[float] | None = None) -> float:
    """DSR: probability the best of ``n_trials`` has a real edge.

    ``trial_sharpes`` are the per-period Sharpe ratios of every trial run
    (used for their variance). Below ~0.95 the winner is plausibly luck.
    """
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        var = float(np.var(trial_sharpes, ddof=1))
    else:
        var = 1.0 / max(len(r) - 1, 1)  # SR std error under H0, a guess when trials unknown
    sr0 = expected_max_sharpe(n_trials, var)
    return probabilistic_sharpe(r, sr_benchmark=sr0)


def summarize(r: pd.Series, periods: int = TRADING_DAYS) -> dict:
    r = pd.Series(r).astype(float)
    return {
        "total_return": total_return(r),
        "cagr": cagr(r, periods),
        "sharpe": sharpe(r, periods),
        "sortino": sortino(r, periods),
        "max_drawdown": max_drawdown(r),
        "calmar": calmar(r),
        "volatility": float(r.std(ddof=1) * math.sqrt(periods)) if len(r) > 1 else 0.0,
        "mean_daily_return": float(r.mean()) if len(r) else 0.0,
        "log_growth": log_growth(r, periods),
        "cvar_5": cvar(r, 0.05),
        "psr": probabilistic_sharpe(r),
        "days": int(len(r)),
    }


OBJECTIVES: dict[str, Callable[[pd.Series], float]] = {
    "sharpe": sharpe,
    "sortino": sortino,
    "cagr": cagr,
    "calmar": calmar,
    "log_growth": log_growth,
    "total_return": total_return,
    "mean_return": lambda r: float(np.mean(r)) * TRADING_DAYS if len(r) else 0.0,
}


def objective(name: str) -> Callable[[pd.Series], float]:
    try:
        return OBJECTIVES[name]
    except KeyError:
        raise ValueError(f"unknown objective {name!r}; choose from {sorted(OBJECTIVES)}") from None
