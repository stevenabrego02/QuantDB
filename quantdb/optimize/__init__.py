"""Strategy optimization: parameter sweeps, walk-forward testing, overfitting
guards, and (in ``quantdb.optimize.rl``) a Gymnasium environment for RL.

Needs the ``optimize`` extra: ``pip install -e .[optimize]``.
"""
from . import metrics
from .overfit import GuardReport, block_bootstrap_sharpe, guard_report, pbo_cscv
from .runner import BacktestResult, CostModel, EngineRunner, FunctionRunner
from .space import Param, SearchSpace
from .sweep import SweepResult, grid_search, random_search, run_trials
from .walkforward import WalkForwardResult, make_folds, robust_pick, walk_forward

__all__ = ["metrics", "GuardReport", "block_bootstrap_sharpe", "guard_report", "pbo_cscv", "BacktestResult",
           "CostModel", "EngineRunner", "FunctionRunner", "Param", "SearchSpace", "SweepResult", "grid_search",
           "random_search", "run_trials", "WalkForwardResult", "make_folds", "robust_pick", "walk_forward"]
