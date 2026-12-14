"""Does a signal add out-of-sample value? Three tests, from cheapest to most relevant.

1. ``event_study``: are moves bigger around FOMC / CPI / jobs / OPEX / earnings? Tells you
   whether an event matters for option pricing at all (it usually does; the question is whether
   implied vol already prices it).
2. ``incremental_value``: walk-forward (expanding, purged) ridge forecasts of a target such as
   next-5-day realized vol, with base features vs base + candidate features. Reports out-of-sample
   R^2 for both, a Diebold-Mariano test with Newey-West errors, and a *placebo* p-value: the same
   test with the candidate features block-shuffled in time, repeated. A real signal must beat
   nearly all of its placebos.
3. ``gate_test``: does a rule built from the signal (e.g. "no new short premium when a macro
   event is inside the hold window") improve a strategy's out-of-sample returns? Block-bootstrap
   CI of the Sharpe difference.

Everything is chronological; nothing is shuffled except the placebo features.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as st

from .store import Signal


# --------------------------------------------------------------------------- targets

def forward_realized_vol(close: pd.Series, horizon: int = 5) -> pd.Series:
    """Annualized realized vol over the next ``horizon`` days (t+1..t+h), aligned to day t."""
    r = np.log(close).diff()
    return (r[::-1].rolling(horizon).std()[::-1].shift(-1) * np.sqrt(252)).rename(f"fwd_rv_{horizon}")


def forward_abs_return(close: pd.Series, horizon: int = 1) -> pd.Series:
    return (np.log(close).shift(-horizon) - np.log(close)).abs().rename(f"fwd_absret_{horizon}")


def forward_return(close: pd.Series, horizon: int = 5) -> pd.Series:
    return (np.log(close).shift(-horizon) - np.log(close)).rename(f"fwd_ret_{horizon}")


# --------------------------------------------------------------------------- 1. event study

def event_study(close: pd.Series, events: list[Signal], window: int = 3, name: str = "") -> pd.DataFrame:
    """Mean |daily log return| by trading-day offset to each event, relative to all days.
    The event-day return is close(t-1) -> close(t), which includes a 08:30 or 14:00 release."""
    r = np.log(close).diff().abs().dropna()
    base = r.mean()
    pos = {d: i for i, d in enumerate(r.index.normalize())}
    rows = []
    days = sorted({pd.Timestamp(e.event_time.date()) for e in events})
    hits = [pos[d] for d in days if d in pos]
    for k in range(-window, window + 1):
        vals = [r.iloc[i + k] for i in hits if 0 <= i + k < len(r)]
        if not vals:
            continue
        others = r.drop(r.index[[i + k for i in hits if 0 <= i + k < len(r)]])
        t, p = st.ttest_ind(vals, others, equal_var=False)
        rows.append({"event": name, "offset": k, "n": len(vals), "mean_abs_ret": float(np.mean(vals)),
                     "ratio_vs_all": float(np.mean(vals) / base), "p_value": float(p)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 2. incremental value

def _ridge_fit_predict(Xtr, ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    k = A.shape[1]
    w = np.linalg.solve(A.T @ A + alpha * len(A) * np.eye(k), A.T @ (ytr - ym))
    return B @ w + ym


def _walk_forward_pred(X: np.ndarray, y: np.ndarray, min_train: int, step: int, purge: int, alpha: float) -> np.ndarray:
    pred = np.full(len(y), np.nan)
    for s in range(min_train, len(y), step):
        tr_end = s - purge
        if tr_end < 30:
            continue
        e = min(s + step, len(y))
        pred[s:e] = _ridge_fit_predict(X[:tr_end], y[:tr_end], X[s:e], alpha)
    return pred


def _newey_west_t(d: np.ndarray, lags: int) -> float:
    d = d - d.mean()
    n = len(d)
    gamma0 = d @ d / n
    v = gamma0 + 2 * sum((1 - l / (lags + 1)) * (d[l:] @ d[:-l]) / n for l in range(1, lags + 1))
    return float(np.sqrt(max(v, 1e-18) / n))


def _block_shuffle(X: np.ndarray, block: int, rng) -> np.ndarray:
    n = len(X)
    starts = np.arange(0, n, block)
    order = rng.permutation(len(starts))
    idx = np.concatenate([np.arange(starts[i], min(starts[i] + block, n)) for i in order])
    return X[idx]


@dataclass
class IncrementalResult:
    target: str
    n_oos: int
    r2_base: float
    r2_full: float
    mse_improvement: float  # fraction of base MSE removed by adding the candidates
    dm_t: float  # > 0 means the full model has lower loss
    dm_p: float  # one-sided
    placebo_p: float  # share of placebo runs that improved at least as much
    verdict: str

    def __str__(self):
        return (f"{self.target}: OOS R2 {self.r2_base:.3f} -> {self.r2_full:.3f} "
                f"(MSE change {-self.mse_improvement:+.1%}), DM t={self.dm_t:.2f} p={self.dm_p:.3f}, "
                f"placebo p={self.placebo_p:.3f} over {self.n_oos} OOS days => {self.verdict}")


def incremental_value(target: pd.Series, base: pd.DataFrame, candidates: pd.DataFrame, min_train: int = 504,
                      step: int = 63, purge: int | None = None, alpha: float = 1.0, n_placebo: int = 50,
                      placebo_block: int = 21, seed: int = 0) -> IncrementalResult:
    """Walk-forward test of whether ``candidates`` improve forecasts of ``target`` beyond ``base``.
    ``purge`` defaults to the target horizon parsed from its name (``fwd_rv_5`` -> 5) or 5."""
    if purge is None:
        tail = str(target.name or "").rsplit("_", 1)[-1]
        purge = int(tail) if tail.isdigit() else 5
    df = pd.concat([target.rename("_y"), base.add_prefix("b_"), candidates.add_prefix("c_")], axis=1)
    df = df.replace([np.inf, -np.inf], np.nan).ffill().dropna()
    y = df["_y"].values
    Xb = df[[c for c in df if c.startswith("b_")]].values
    Xc = df[[c for c in df if c.startswith("c_")]].values
    if len(y) < min_train + step:
        raise ValueError(f"need at least {min_train + step} aligned rows, have {len(y)}")
    pb = _walk_forward_pred(Xb, y, min_train, step, purge, alpha) if Xb.shape[1] else None
    if pb is None:  # no base features: compare against an expanding-mean forecast
        pb = np.full(len(y), np.nan)
        for s in range(min_train, len(y), step):
            pb[s:s + step] = y[: s - purge].mean()
    pf = _walk_forward_pred(np.hstack([Xb, Xc]), y, min_train, step, purge, alpha)
    m = ~np.isnan(pb) & ~np.isnan(pf)
    yy, eb, ef = y[m], (y[m] - pb[m]) ** 2, (y[m] - pf[m]) ** 2
    naive = np.full(len(y), np.nan)
    for s in range(min_train, len(y), step):
        naive[s:s + step] = y[: s - purge].mean()
    en = (yy - naive[m]) ** 2
    d = eb - ef
    se = _newey_west_t(d, max(purge, 1))
    dm_t = float(d.mean() / se)
    dm_p = float(1 - st.norm.cdf(dm_t))
    gain = float(d.mean() / eb.mean())
    rng = np.random.default_rng(seed)
    better = 0
    for _ in range(n_placebo):
        Xp = _block_shuffle(Xc, placebo_block, rng)
        pp = _walk_forward_pred(np.hstack([Xb, Xp]), y, min_train, step, purge, alpha)
        better += float(((y[m] - pp[m]) ** 2).mean()) <= ef.mean()
    placebo_p = (better + 1) / (n_placebo + 1)
    verdict = ("adds value" if dm_p < 0.05 and placebo_p < 0.05 and gain > 0 else
               "weak / inconclusive" if gain > 0.01 and (dm_p < 0.2 or placebo_p < 0.2) else "no out-of-sample value")
    return IncrementalResult(str(target.name), int(m.sum()), float(1 - eb.mean() / en.mean()),
                             float(1 - ef.mean() / en.mean()), gain, dm_t, dm_p, float(placebo_p), verdict)


# --------------------------------------------------------------------------- 3. gate test

def gate_test(returns: pd.Series, allow: pd.Series, n_boot: int = 2000, block: int = 21, seed: int = 0) -> dict:
    """Compare a strategy's daily returns with a gated version that is flat on days ``allow`` is
    False (``allow`` must be decided at t-1 close, i.e. already shifted). Block bootstrap of the
    annualized Sharpe difference. Use the out-of-sample stretch only."""
    df = pd.concat([returns.rename("r"), allow.rename("a")], axis=1).dropna()
    r, g = df["r"].values, df["r"].values * df["a"].astype(float).values

    def sh(x):
        s = x.std()
        return float(x.mean() / s * np.sqrt(252)) if s > 0 else 0.0

    rng = np.random.default_rng(seed)
    n = len(r)
    diffs = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block, size=n // block + 1)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        diffs.append(sh(g[idx]) - sh(r[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"sharpe_base": sh(r), "sharpe_gated": sh(g), "sharpe_diff": sh(g) - sh(r),
            "ci95": (float(lo), float(hi)), "p_gated_better": float(np.mean(np.array(diffs) > 0)),
            "days_flat": float(1 - df["a"].mean()), "max_dd_base": _mdd(r), "max_dd_gated": _mdd(g)}


def _mdd(r):
    eq = np.cumprod(1 + r)
    return float((eq / np.maximum.accumulate(eq) - 1).min())
