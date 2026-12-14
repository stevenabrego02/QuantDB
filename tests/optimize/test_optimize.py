import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
from quantdb.optimize import (FunctionRunner, Param, SearchSpace, grid_search, guard_report, make_folds, metrics as M,
                              pbo_cscv, random_search, robust_pick, walk_forward)
from quantdb.optimize import synthetic as syn

MKT = syn.synthetic_market("2014-01-01", "2020-12-31", seed=3)


def short_vol(params, start, end):
    return syn.short_vol_sleeve(MKT, params, start, end)


def noise(params, start, end):
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(int(params["seed"]))
    return pd.Series(rng.normal(0, 0.01, len(idx)), idx)


def test_param_grid_and_snap():
    p = Param("w", kind="int", low=5, high=20, step=5)
    assert p.grid(10) == [5, 10, 15, 20]
    f = Param("d", kind="float", low=0.1, high=0.3, step=0.05)
    assert all(abs((v - 0.1) / 0.05 - round((v - 0.1) / 0.05)) < 1e-9 for v in f.grid(10))
    s = SearchSpace.from_dict({"a": {"kind": "bool"}, "b": {"kind": "choice", "choices": ["x", "y", "z"]}})
    assert s.grid_size() == 6 and len(list(s.grid())) == 6


def test_metrics_known_values():
    r = pd.Series([0.1, -0.1])
    assert M.total_return(r) == pytest.approx(-0.01)
    assert M.max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    assert M.sharpe(pd.Series([0.01] * 10)) == 0.0  # zero variance guard


def test_random_search_finds_better_than_default():
    space = SearchSpace.from_dict(syn.SHORT_VOL_SPACE)
    sw = random_search(FunctionRunner(short_vol), None, space, "2015-01-01", "2017-12-31", objective="log_growth",
                       n_trials=30)
    assert sw.n_trials == 30
    assert sw.best["score"] >= sw.table.loc[0, "score"]  # trial 0 is the default
    assert set(sw.best_params) == set(space.params)


def test_grid_search_guard_on_size():
    space = SearchSpace.from_dict(syn.SHORT_VOL_SPACE)
    with pytest.raises(ValueError):
        grid_search(FunctionRunner(short_vol), None, space, "2015-01-01", "2016-01-01", points_per_dim=20,
                    max_trials=100)


def test_folds_do_not_overlap_and_respect_purge():
    folds = make_folds("2015-01-01", "2020-12-31", train_days=252, test_days=63, purge_days=10)
    for f in folds:
        assert f.train_end < f.test_start
        assert len(pd.bdate_range(f.train_end, f.test_start)) - 2 == 10
    for a, b in zip(folds, folds[1:]):
        assert a.test_end < b.test_start


def test_walk_forward_oos_is_only_test_windows():
    space = SearchSpace.from_dict(syn.SHORT_VOL_SPACE)
    wf = walk_forward(FunctionRunner(short_vol), None, space, "2014-06-01", "2020-12-31", train_days=252,
                      test_days=126, n_trials=10)
    assert len(wf.folds) == len(wf.chosen) >= 4
    first_test = wf.folds[0].test_start
    assert wf.oos_returns.index.min() >= first_test
    assert wf.oos_returns.index.is_monotonic_increasing
    assert np.isfinite(wf.efficiency)


def test_pure_noise_is_flagged_as_overfit():
    space = SearchSpace({"seed": Param("seed", kind="int", low=0, high=10_000)})
    sw = random_search(FunctionRunner(noise), None, space, "2016-01-01", "2019-12-31", n_trials=40, seed=1)
    assert sw.deflated_sharpe() < 0.95  # best of 40 coin flips is not significant
    assert pbo_cscv(sw.returns_matrix())["pbo"] > 0.3
    assert guard_report(sweep=sw).verdict in ("warn", "fail")


def test_robust_pick_prefers_plateau():
    space = SearchSpace.from_dict({"x": {"kind": "float", "low": 0, "high": 1}})
    xs = np.linspace(0, 1, 41)
    score = np.where(np.abs(xs - 0.9) < 1e-9, 5.0, np.exp(-((xs - 0.3) / 0.1) ** 2) * 3)  # spike at .9, hill at .3
    from quantdb.optimize.sweep import SweepResult
    sw = SweepResult(pd.DataFrame({"trial": range(41), "x": xs, "score": score}), param_names=["x"])
    assert sw.best_params["x"] == pytest.approx(0.9)
    assert robust_pick(sw, space)["x"] == pytest.approx(0.3, abs=0.05)


def test_space_skips_untunable_params():
    class Fake:
        @staticmethod
        def param_space():
            return {"symbol": {"kind": "choice", "default": "SPY", "tunable": False},
                    "delta": {"kind": "float", "low": 0.1, "high": 0.3, "default": 0.16, "tunable": True}}
    assert list(SearchSpace.from_strategy(Fake).params) == ["delta"]
