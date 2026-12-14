"""Walk-forward optimization.

Split history into consecutive folds. In each fold, search parameters on the
in-sample (train) window, then trade the chosen parameters, untouched, on the
following out-of-sample (test) window. Stitch the test windows together: that
stitched curve is the honest estimate of how the optimization process would
have done live.

A gap (``purge_days``) between train and test keeps option positions opened
at the end of training (and features with look-back) from leaking into the
test window. 30 days fits a typical 30-45 DTE options book (GUESS).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from . import metrics as M
from .runner import Runner
from .space import SearchSpace
from .sweep import SweepResult, grid_search, random_search


@dataclass
class Fold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(start, end, train_days: int = 504, test_days: int = 126, purge_days: int = 30,
               mode: Literal["rolling", "anchored"] = "rolling") -> list[Fold]:
    """Folds on a business-day calendar. Defaults: 2y train, 6m test."""
    days = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end))
    folds, i = [], 0
    while True:
        tr0 = 0 if mode == "anchored" else i
        tr1 = i + train_days - 1
        te0 = tr1 + 1 + purge_days
        te1 = te0 + test_days - 1
        if te0 >= len(days):
            break
        te1 = min(te1, len(days) - 1)
        if te1 - te0 + 1 < max(5, test_days // 4):  # skip a stub final fold
            break
        folds.append(Fold(days[tr0], days[tr1], days[te0], days[te1]))
        i += test_days
    if not folds:
        raise ValueError("date range too short for one train+purge+test fold")
    return folds


def robust_pick(sweep: SweepResult, space: SearchSpace, top_k: int = 10) -> dict:
    """Pick from a parameter *plateau*, not a spike.

    Among the top_k trials, choose the one whose nearby trials (within 10% of
    each numeric range) score best on average. A lone spike surrounded by poor
    neighbours is usually noise.
    """
    t = sweep.table[np.isfinite(sweep.table["score"])]
    if t.empty:
        raise RuntimeError("every trial failed")
    names = sweep.param_names
    numeric = [n for n in names if space.params[n].kind in ("int", "float")]
    if not numeric:
        return sweep.best_params
    spans = {n: (float(space.params[n].high) - float(space.params[n].low)) or 1.0 for n in numeric}
    X = np.column_stack([(t[n].astype(float).values) / spans[n] for n in numeric])
    scores = t["score"].values
    cats = [n for n in names if n not in numeric]
    best_i, best_val = None, -np.inf
    for idx in np.argsort(-scores)[:top_k]:
        same_cat = np.ones(len(t), bool)
        for c in cats:
            same_cat &= (t[c].values == t[c].values[idx])
        d = np.abs(X - X[idx]).max(axis=1)
        mask = same_cat & (d <= 0.10 + 1e-9)
        val = scores[mask].mean()
        if val > best_val:
            best_i, best_val = idx, val
    row = t.iloc[best_i]
    return {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in names}


@dataclass
class WalkForwardResult:
    folds: list[Fold]
    chosen: list[dict]
    in_sample: list[dict]  # stats of the chosen params in-sample
    out_of_sample: list[dict]  # stats of the chosen params out-of-sample
    oos_returns: pd.Series = field(repr=False)
    sweeps: list[SweepResult] = field(repr=False, default_factory=list)
    objective: str = "sharpe"

    @property
    def oos_stats(self) -> dict:
        return M.summarize(self.oos_returns)

    @property
    def efficiency(self) -> float:
        """Walk-forward efficiency: mean OOS objective / mean IS objective.
        Rough rule of thumb: above ~0.5 is healthy; near 0 or negative means
        the in-sample edge did not survive."""
        is_ = np.mean([s["score"] for s in self.in_sample])
        oos = np.mean([s["score"] for s in self.out_of_sample])
        return float(oos / is_) if abs(is_) > 1e-12 else float("nan")

    def report(self) -> pd.DataFrame:
        rows = []
        for f, p, i, o in zip(self.folds, self.chosen, self.in_sample, self.out_of_sample):
            rows.append({
                "train": f"{f.train_start.date()}..{f.train_end.date()}",
                "test": f"{f.test_start.date()}..{f.test_end.date()}",
                **{f"p_{k}": v for k, v in p.items()},
                "is_score": i["score"], "oos_score": o["score"],
                "oos_return": o["total_return"], "oos_maxdd": o["max_drawdown"],
            })
        return pd.DataFrame(rows)


def walk_forward(
    runner: Runner,
    strategy: Any,
    space: SearchSpace,
    start,
    end,
    objective: str = "sharpe",
    train_days: int = 504,
    test_days: int = 126,
    purge_days: int = 30,
    mode: Literal["rolling", "anchored"] = "rolling",
    search: Literal["random", "grid"] = "random",
    n_trials: int = 50,
    points_per_dim: int = 4,
    pick: Literal["best", "robust"] = "robust",
    seed: int = 0,
    **sweep_kw,
) -> WalkForwardResult:
    folds = make_folds(start, end, train_days, test_days, purge_days, mode)
    obj = M.objective(objective)
    chosen, ins, oos, oos_parts, sweeps = [], [], [], [], []
    for k, f in enumerate(folds):
        if search == "grid":
            sw = grid_search(runner, strategy, space, f.train_start, f.train_end, objective, points_per_dim, **sweep_kw)
        else:
            sw = random_search(runner, strategy, space, f.train_start, f.train_end, objective,
                               n_trials=n_trials, seed=seed + k, **sweep_kw)
        sweeps.append(sw)
        params = robust_pick(sw, space) if pick == "robust" else sw.best_params
        chosen.append(params)
        is_res = runner.run(strategy, params, f.train_start, f.train_end)
        ins.append({**is_res.stats, "score": float(obj(is_res.returns))})
        te = runner.run(strategy, params, f.test_start, f.test_end)
        r = te.returns[(te.returns.index >= f.test_start) & (te.returns.index <= f.test_end)]
        oos.append({**M.summarize(r), "score": float(obj(r))})
        oos_parts.append(r)
    stitched = pd.concat(oos_parts).sort_index() if oos_parts else pd.Series(dtype=float)
    stitched = stitched[~stitched.index.duplicated(keep="first")]
    return WalkForwardResult(folds, chosen, ins, oos, stitched, sweeps, objective)
