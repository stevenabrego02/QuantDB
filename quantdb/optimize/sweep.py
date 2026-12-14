"""Parameter sweeps: grid and random search over a SearchSpace.

Every trial's daily returns are kept, because the overfitting guards
(deflated Sharpe, PBO) need the whole set of trials, not just the winner.
"""
from __future__ import annotations

import concurrent.futures as cf
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import metrics as M
from .runner import BacktestResult, Runner
from .space import SearchSpace


@dataclass
class SweepResult:
    table: pd.DataFrame  # one row per trial: params, stats, score
    returns: dict[int, pd.Series] = field(repr=False, default_factory=dict)
    objective: str = "sharpe"
    param_names: list[str] = field(default_factory=list)

    @property
    def best(self) -> pd.Series:
        return self.table.sort_values("score", ascending=False).iloc[0]

    @property
    def best_params(self) -> dict:
        row = self.best
        return {k: _py(row[k]) for k in self.param_names}

    @property
    def n_trials(self) -> int:
        return len(self.table)

    def returns_matrix(self) -> pd.DataFrame:
        """Trials as columns, dates as rows (aligned, missing days = 0)."""
        return pd.DataFrame(self.returns).fillna(0.0)

    def deflated_sharpe(self) -> float:
        """DSR of the best trial, given how many trials were run."""
        trial_srs = [M.sharpe(r, periods=1) for r in self.returns.values()]
        best_id = int(self.best["trial"])
        return M.deflated_sharpe(self.returns[best_id], self.n_trials, trial_srs)


def _py(v):
    if isinstance(v, np.generic):
        return v.item()
    return v


def _run_one(runner: Runner, strategy: Any, params: dict, start, end) -> BacktestResult:
    return runner.run(strategy, params, start, end)


def run_trials(
    runner: Runner,
    strategy: Any,
    candidates: list[dict],
    start,
    end,
    objective: str = "sharpe",
    n_jobs: int = 1,
    min_trades: int | None = None,
) -> SweepResult:
    """Run ``candidates`` and score them. ``n_jobs>1`` uses processes, so the
    runner and strategy must be picklable (FunctionRunner with a top-level
    function is)."""
    results: list[BacktestResult | Exception] = [None] * len(candidates)  # type: ignore
    if n_jobs > 1 and len(candidates) > 1:
        with cf.ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futs = {ex.submit(_run_one, runner, strategy, p, start, end): i for i, p in enumerate(candidates)}
            for f in cf.as_completed(futs):
                i = futs[f]
                try:
                    results[i] = f.result()
                except Exception as e:  # keep going; record failure
                    results[i] = e
    else:
        for i, p in enumerate(candidates):
            try:
                results[i] = _run_one(runner, strategy, p, start, end)
            except Exception as e:
                results[i] = e

    obj = M.objective(objective)
    rows, rets = [], {}
    for i, (p, res) in enumerate(zip(candidates, results)):
        row = {"trial": i, **p}
        if isinstance(res, Exception):
            row.update(score=-math.inf, error=repr(res))
        else:
            row.update(res.stats)
            score = float(obj(res.returns))
            if min_trades is not None and res.trades is not None and res.trades < min_trades:
                score = -math.inf  # too few trades to trust
            row["score"] = score
            rets[i] = res.returns
        rows.append(row)
    table = pd.DataFrame(rows)
    return SweepResult(table=table, returns=rets, objective=objective, param_names=list(candidates[0]) if candidates else [])


def grid_search(runner, strategy, space: SearchSpace, start, end, objective="sharpe",
                points_per_dim: int = 5, max_trials: int | None = 2000, **kw) -> SweepResult:
    n = space.grid_size(points_per_dim)
    if max_trials is not None and n > max_trials:
        raise ValueError(f"grid has {n} points (> max_trials={max_trials}); lower points_per_dim or use random_search")
    return run_trials(runner, strategy, list(space.grid(points_per_dim)), start, end, objective, **kw)


def random_search(runner, strategy, space: SearchSpace, start, end, objective="sharpe",
                  n_trials: int = 100, seed: int = 0, include_default: bool = True, **kw) -> SweepResult:
    rng = np.random.default_rng(seed)
    cands = []
    if include_default and space.defaults() and len(space.defaults()) == len(space):
        cands.append(space.defaults())
    seen = {tuple(sorted(c.items())) for c in cands}
    tries = 0
    while len(cands) < n_trials and tries < n_trials * 20:
        tries += 1
        c = space.sample(rng)
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            cands.append(c)
    return run_trials(runner, strategy, cands, start, end, objective, **kw)
