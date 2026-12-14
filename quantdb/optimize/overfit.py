"""Overfitting guards.

- PBO (probability of backtest overfitting) via combinatorially symmetric
  cross-validation, Bailey, Borwein, Lopez de Prado & Zhu (2015).
- Deflated Sharpe ratio (see metrics.deflated_sharpe).
- Block-bootstrap confidence interval for the Sharpe ratio.
- ``guard_report`` rolls these up into a pass/warn/fail verdict.

Thresholds below are common rules of thumb, not laws (GUESS where noted).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics as M


def pbo_cscv(returns: pd.DataFrame, n_splits: int = 16, metric=None, max_combos: int = 2000, seed: int = 0) -> dict:
    """Probability that the in-sample winner ranks below median out-of-sample.

    ``returns``: dates x trials (every configuration you tried).
    ``n_splits``: even number of time blocks S; all C(S, S/2) train/test
    combinations are evaluated (sampled down to ``max_combos``).
    PBO > 0.5 means picking the in-sample best is worse than a coin flip.
    """
    metric = metric or (lambda x: M.sharpe(x, periods=1))
    R = returns.dropna(how="all").fillna(0.0).values
    T, N = R.shape
    if N < 2:
        raise ValueError("PBO needs at least 2 trials")
    if n_splits % 2:
        n_splits += 1
    n_splits = min(n_splits, max(2, (T // 10) // 2 * 2))
    blocks = np.array_split(np.arange(T), n_splits)
    combos = list(itertools.combinations(range(n_splits), n_splits // 2))
    rng = np.random.default_rng(seed)
    if len(combos) > max_combos:
        combos = [combos[i] for i in rng.choice(len(combos), max_combos, replace=False)]

    def score(rows):
        X = R[rows]
        mu, sd = X.mean(0), X.std(0, ddof=1)
        return np.where(sd > 1e-12, mu / np.where(sd > 1e-12, sd, 1), 0.0)

    logits, oos_of_best = [], []
    for c in combos:
        tr = np.concatenate([blocks[i] for i in c])
        te = np.concatenate([blocks[i] for i in range(n_splits) if i not in c])
        is_s, oos_s = score(tr), score(te)
        b = int(np.argmax(is_s))
        rank = (oos_s < oos_s[b]).sum() + 0.5 * ((oos_s == oos_s[b]).sum() - 1)
        w = (rank + 1) / (N + 1)  # relative rank in (0, 1)
        logits.append(math.log(w / (1 - w)))
        oos_of_best.append(oos_s[b])
    logits = np.array(logits)
    return {
        "pbo": float((logits <= 0).mean()),
        "logit_median": float(np.median(logits)),
        "oos_sharpe_of_is_best_mean": float(np.mean(oos_of_best)),
        "n_combinations": len(combos),
        "n_trials": N,
    }


def block_bootstrap_sharpe(r: pd.Series, n_boot: int = 2000, block: int = 21, alpha: float = 0.05, seed: int = 0) -> dict:
    """Moving-block bootstrap CI for the annualized Sharpe (keeps autocorrelation)."""
    x = np.asarray(r, dtype=float)
    n = len(x)
    if n < block * 2:
        return {"sharpe": M.sharpe(x), "lo": float("nan"), "hi": float("nan"), "p_le_0": float("nan")}
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    S = x[idx]
    sd = S.std(1, ddof=1)
    srs = np.where(sd > 1e-12, S.mean(1) / np.where(sd > 1e-12, sd, 1), 0.0) * math.sqrt(M.TRADING_DAYS)
    return {
        "sharpe": M.sharpe(x),
        "lo": float(np.quantile(srs, alpha / 2)),
        "hi": float(np.quantile(srs, 1 - alpha / 2)),
        "p_le_0": float((srs <= 0).mean()),
    }


@dataclass
class GuardReport:
    verdict: str  # "pass" | "warn" | "fail"
    checks: list[dict]

    def __str__(self):
        lines = [f"Overfitting guard: {self.verdict.upper()}"]
        for c in self.checks:
            lines.append(f"  [{c['status']:>4}] {c['name']}: {c['value']}  ({c['rule']})")
        return "\n".join(lines)


def guard_report(sweep=None, walk_forward=None, min_oos_days: int = 252, min_trades: int = 30) -> GuardReport:
    """Run every applicable check. Pass a SweepResult and/or WalkForwardResult."""
    checks = []

    def add(name, value, status, rule):
        checks.append({"name": name, "value": value, "status": status, "rule": rule})

    if sweep is not None and sweep.n_trials >= 2:
        dsr = sweep.deflated_sharpe()
        add("Deflated Sharpe of best trial", round(dsr, 3),
            "pass" if dsr >= 0.95 else "warn" if dsr >= 0.80 else "fail", ">= 0.95 pass, < 0.80 fail")
        mat = sweep.returns_matrix()
        if mat.shape[1] >= 4 and len(mat) >= 40:
            p = pbo_cscv(mat)["pbo"]
            add("Probability of backtest overfitting", round(p, 3),
                "pass" if p <= 0.25 else "warn" if p <= 0.5 else "fail", "<= 0.25 pass, > 0.5 fail")
        trades = sweep.best.get("trades") if hasattr(sweep.best, "get") else None
        if trades is not None and not (isinstance(trades, float) and math.isnan(trades)):
            add("Trades in best trial", int(trades), "pass" if trades >= min_trades else "warn", f">= {min_trades}")

    if walk_forward is not None:
        wfe = walk_forward.efficiency
        add("Walk-forward efficiency", round(wfe, 3) if np.isfinite(wfe) else wfe,
            "pass" if wfe >= 0.5 else "warn" if wfe > 0 else "fail", ">= 0.5 pass, <= 0 fail (GUESS thresholds)")
        r = walk_forward.oos_returns
        add("Out-of-sample days", len(r), "pass" if len(r) >= min_oos_days else "warn", f">= {min_oos_days}")
        bs = block_bootstrap_sharpe(r)
        add("OOS Sharpe 95% CI", f"{bs['sharpe']:.2f} [{bs['lo']:.2f}, {bs['hi']:.2f}]",
            "pass" if bs["lo"] > 0 else "warn" if bs["sharpe"] > 0 else "fail", "lower bound > 0 pass")
        psr = M.probabilistic_sharpe(r)
        add("OOS probabilistic Sharpe", round(psr, 3),
            "pass" if psr >= 0.95 else "warn" if psr >= 0.8 else "fail", ">= 0.95 pass")

    order = {"pass": 0, "warn": 1, "fail": 2}
    worst = max((order[c["status"]] for c in checks), default=1)
    verdict = {0: "pass", 1: "warn", 2: "fail"}[worst]
    return GuardReport(verdict, checks)
