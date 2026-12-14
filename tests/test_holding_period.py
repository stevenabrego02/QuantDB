import math

import numpy as np
import pandas as pd

from quantdb.research import holding_period as hp


def _write_market(folder):
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2017-01-02", "2023-12-29")
    n = len(d)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    o = c * np.exp(rng.normal(0, 0.003, n))
    frame = pd.DataFrame({"date": d, "open": o, "high": np.maximum(o, c) * 1.003,
                          "low": np.minimum(o, c) * 0.997, "close": c, "volume": 1})
    frame.to_csv(folder / "SPY.csv", index=False)
    v = np.full(n, 18.0)
    pd.DataFrame({"date": d, "open": v, "high": v, "low": v, "close": v}).to_csv(folder / "VIX.csv", index=False)


def test_pricing_and_fees():
    call = hp.bs(100, 100, 30 / 365, 0.03, 0.0, 0.2, True)
    put = hp.bs(100, 100, 30 / 365, 0.03, 0.0, 0.2, False)
    assert abs(call - put - (100 - 100 * math.exp(-0.03 * 30 / 365))) < 1e-9  # put-call parity
    assert hp.close_fee(1, 0.0) == 0.0  # expired worthless: no closing trade
    assert hp.open_fee(2) == 2 * (hp.COMMISSION + hp.ORF)


def test_kelly_and_sizing():
    r = np.array([1.0] * 40 + [-1.0] * 60)  # loses money on average
    assert hp.kelly_fraction(r) == 0.0
    r = np.array([2.0] * 50 + [-1.0] * 50)  # p=.5, W=2, L=1 -> f* = .5/1 - .5/2 = .25
    assert abs(hp.kelly_fraction(r) - 0.25) < 0.01
    sz = hp.sizing(r, 50, 250)
    assert sz["edge_proven"] and 0 < sz["recommended_fraction"] <= 0.125 + 1e-9


def test_study_runs(tmp_path):
    _write_market(tmp_path)
    cfgs = [hp.Config("multi_day", "always_call", 7, 3, 0.3), hp.Config("monthly", "trend", 45, 21, 0.5),
            hp.Config("intraday", "always_call", 0, 0, 0.5), hp.Config("multi_week", "straddle", 30, 10, 0.5)]
    res = hp.Study(str(tmp_path), is_start="2017-04-03", is_end="2020-12-31", oos_start="2021-01-01",
                   min_is_trades=5, workers=1).run(cfgs, progress=False)
    b = res["best"]["multi_day"]
    assert b["oos"]["n"] > 50
    assert all(-1.0 <= t[1] for t in b["trades"])  # a long option cannot lose more than its premium
