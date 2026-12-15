"""Walk-forward study: can an RL agent that switches between strategies beat holding a call?

    python -m quantdb.research.rl_allocator --data data --sleeves research/rl/sleeves --out research/rl

Setup
-----
* Sleeves: daily equity curves of every systematic strategy variant on SPY/QQQ, each a full engine
  backtest sized for a $5K account (``quantdb.research.rl_sleeves``), plus T-bill cash from ^IRX.
* Agent: each decision day it puts the whole account into one sleeve (a $5K account can't split one
  contract across strategies). The policy is linear in ~5-10 market features (trend, realized vol,
  VIX level/rank/term structure, VXN-VIX, QQQ-vs-SPY momentum) plus its current holding.
  Reward = log growth (Kelly objective). Switching costs 1.5% of equity (GUESS: crossing option
  spreads on both sleeves).
* Purged, anchored walk-forward: train on 2018 .. test start - 21 business days, test on the next
  6 months, roll forward; tests cover 2021-01 .. 2026-12 and are never used for any choice. Inside
  each train window the last 20% is validation for early stopping; which sleeves the agent may use
  (top 6 strategies by train-only log growth, plus cash and the two hold-a-call sleeves) is chosen
  on the rest.
* Overfitting guards: tiny linear policy with L2, 3-seed weight averaging, monthly decisions,
  a pre-declared primary config, deflated Sharpe over all configs tried, PBO (CSCV) across configs,
  a placebo run with block-shuffled features (if it does as well, the features carry no signal),
  and a paired block bootstrap of the difference vs each benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from quantdb.optimize import metrics as M
from quantdb.optimize.overfit import block_bootstrap_sharpe, pbo_cscv
from quantdb.optimize.rl.env import FeatureScaler
from quantdb.optimize.rl.fast import DiscreteSim, train_ensemble

START = "2018-01-02"  # after 252-day signal warm-up
FIRST_TEST = "2021-01-04"
TEST_DAYS = 126
PURGE = 21
CASH0 = 5_000

FEATURES_SMALL = ["spy_ret_63", "spy_trend", "vix_rank", "vix_term", "qqq_rel_63"]
FEATURES_FULL = FEATURES_SMALL + ["spy_ret_21", "spy_rv_21", "vix", "vxn_vix", "spy_dd_63"]

CONFIGS = {  # name: (decision_every, l2, features)
    "rl_primary": (21, 0.03, FEATURES_SMALL),  # declared before any test result was seen
    "rl_monthly_lowreg_small": (21, 0.003, FEATURES_SMALL),
    "rl_monthly_full": (21, 0.03, FEATURES_FULL),
    "rl_monthly_lowreg_full": (21, 0.003, FEATURES_FULL),
    "rl_weekly_small": (5, 0.03, FEATURES_SMALL),
    "rl_weekly_lowreg_small": (5, 0.003, FEATURES_SMALL),
    "rl_weekly_full": (5, 0.03, FEATURES_FULL),
    "rl_weekly_lowreg_full": (5, 0.003, FEATURES_FULL),
}
SWITCH_COST = 0.0075  # per unit turnover; a switch is 2 units = 1.5% of equity
TOP_N = 6


def _csv(data: Path, name: str) -> pd.Series:
    df = pd.read_csv(data / f"{name}.csv", parse_dates=["date"]).set_index("date")
    return df["close"].astype(float)


def market_features(data: Path) -> pd.DataFrame:
    spy, qqq, vix, vix9d, vxn = (_csv(data, n) for n in ("SPY", "QQQ", "VIX", "VIX9D", "VXN"))
    idx = spy.index
    vix, vix9d, vxn, qqq = (s.reindex(idx).ffill() for s in (vix, vix9d, vxn, qqq))
    lr = np.log(spy).diff()
    f = pd.DataFrame(index=idx)
    f["spy_ret_21"] = np.log(spy / spy.shift(21))
    f["spy_ret_63"] = np.log(spy / spy.shift(63))
    f["qqq_rel_63"] = np.log(qqq / qqq.shift(63)) - f["spy_ret_63"]
    f["spy_rv_21"] = lr.rolling(21).std() * math.sqrt(252)
    f["spy_trend"] = spy.rolling(50).mean() / spy.rolling(200).mean() - 1
    f["spy_dd_63"] = spy / spy.rolling(63).max() - 1
    f["vix"] = vix
    lo, hi = vix.rolling(252).min(), vix.rolling(252).max()
    f["vix_rank"] = (vix - lo) / (hi - lo)
    f["vix_term"] = vix9d / vix - 1
    f["vxn_vix"] = vxn - vix
    return f


def cash_sleeve(data: Path, index: pd.DatetimeIndex) -> pd.Series:
    irx = _csv(data, "IRX").reindex(index).ffill().bfill()
    return irx / 100 / 252


def folds(index: pd.DatetimeIndex) -> list[dict]:
    idx = index[index >= pd.Timestamp(START)]
    pos0 = int(np.searchsorted(idx, pd.Timestamp(FIRST_TEST)))
    out = []
    p = pos0
    while p < len(idx) - 5:
        te_end = min(p + TEST_DAYS, len(idx) - 1)
        tr_end = p - PURGE
        n_tr = tr_end
        va_start = int(n_tr * 0.8)
        out.append({"train": (0, va_start - PURGE), "val": (va_start, tr_end), "test": (p, te_end),
                    "dates": {k: (str(idx[a].date()), str(idx[b].date())) for k, (a, b) in
                              {"train": (0, va_start - PURGE), "val": (va_start, tr_end), "test": (p, te_end)}.items()}})
        p = te_end
    return out


def select_sleeves(R: pd.DataFrame, meta: dict, train: slice) -> list[str]:
    """Best variant per strategy/symbol by train log growth, keep the top N that grew; always
    allow cash and the hold-a-call sleeves."""
    lg = R.iloc[train].apply(M.log_growth)
    groups: dict[tuple, tuple[str, float]] = {}
    for sid, g in lg.items():
        if sid == "cash" or sid.startswith("hold_call"):
            continue
        key = (meta[sid]["name"], meta[sid]["symbol"])
        if key not in groups or g > groups[key][1]:
            groups[key] = (sid, g)
    ranked = sorted((v for v in groups.values() if v[1] > 0), key=lambda x: -x[1])[:TOP_N]
    base = ["cash"] + [c for c in R.columns if c.startswith("hold_call")]
    return base + [sid for sid, _ in ranked]


def block_shuffle(F: np.ndarray, block: int, rng) -> np.ndarray:
    n = len(F)
    blocks = [F[i:i + block] for i in range(0, n, block)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])[:n]


def run_study(data: Path, sleeves_dir: Path, out: Path, seeds=(0, 1, 2), quick: bool = False) -> dict:
    from .rl_sleeves import load_sleeves
    R, meta = load_sleeves(str(sleeves_dir))
    feats = market_features(data)
    idx = R.index.intersection(feats.dropna().index)
    idx = idx[idx >= pd.Timestamp(START)]
    R = R.loc[idx]
    R["cash"] = cash_sleeve(data, idx).values
    feats = feats.loc[idx]
    spy_shares = _csv(data, "SPY").pct_change().reindex(idx).fillna(0.0)
    fl = folds(idx)
    configs = dict(list(CONFIGS.items())[:2]) if quick else dict(CONFIGS)
    configs["placebo_shuffled_features"] = CONFIGS["rl_primary"]
    kw = dict(iterations=12 if quick else 30, population=48 if quick else 64, episodes=6 if quick else 8)

    oos: dict[str, list[pd.Series]] = {k: [] for k in list(configs) + ["best_train_sleeve", "cash", "spy_shares"]
                                        + [c for c in R.columns if c.startswith("hold_call")]}
    fold_log, actions = [], {k: [] for k in configs}
    rng = np.random.default_rng(123)
    for fi, f in enumerate(fl):
        tr, va, te = (slice(*f[k]) for k in ("train", "val", "test"))
        cols = select_sleeves(R, meta, tr)
        Rk = R[cols].values
        test_dates = idx[te.start + 1: te.stop + 1]
        entry = {"fold": fi, **f["dates"], "sleeves": cols, "configs": {}}
        for name, (every, l2, fset) in configs.items():
            Fraw = feats[fset]
            scaler = FeatureScaler.fit(Fraw.iloc[: va.stop])  # train+val only
            F = scaler(Fraw.values).astype(float)
            if name.startswith("placebo"):
                F = block_shuffle(F, 21, rng)
            sim = DiscreteSim(F, Rk, cost=SWITCH_COST, decision_every=every)
            theta = train_ensemble(sim, (tr.start, tr.stop), (va.start, va.stop), seeds=seeds, l2=l2, **kw)
            is_lg = float(sim.run(theta[None], tr.start, va.stop)[0]) / max(1, va.stop - tr.start) * 252
            _, rets, acts = sim.run(theta[None], te.start, te.stop, record=True)
            oos[name].append(pd.Series(rets[:, 0], index=test_dates))
            actions[name] += [cols[a] for a in acts[:, 0]]
            entry["configs"][name] = {"is_log_growth": is_lg, "oos_log_growth": M.log_growth(rets[:, 0])}
        best = R[cols].iloc[tr].apply(M.log_growth).drop(["cash"]).idxmax()
        entry["best_train_sleeve"] = best
        oos["best_train_sleeve"].append(R[best].loc[test_dates])
        oos["cash"].append(R["cash"].loc[test_dates])
        oos["spy_shares"].append(spy_shares.loc[test_dates])
        for c in R.columns:
            if c.startswith("hold_call"):
                oos[c].append(R[c].loc[test_dates])
        fold_log.append(entry)
        print(f"fold {fi}: test {f['dates']['test']} sleeves={len(cols)} "
              f"primary OOS lg={entry['configs'].get('rl_primary', {}).get('oos_log_growth', float('nan')):+.3f}",
              flush=True)

    curves = pd.DataFrame({k: pd.concat(v) for k, v in oos.items()}).fillna(0.0)
    return summarize(curves, fold_log, actions, list(configs), out)


def paired_diff(a: pd.Series, b: pd.Series, n_boot: int = 4000, block: int = 21, seed: int = 0) -> dict:
    """Annualized log-growth difference a - b with a moving-block bootstrap CI."""
    d = (np.log1p(a) - np.log1p(b)).values
    n = len(d)
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    boot = d[idx].mean(1) * 252
    return {"diff_per_year": float(d.mean() * 252), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "p_a_better": float((boot > 0).mean())}


def summarize(curves: pd.DataFrame, fold_log, actions, rl_names, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    for c in curves.columns:
        r = curves[c]
        s = M.summarize(r)
        s["final_usd_from_5k"] = float(CASH0 * np.prod(1 + r.values))
        table[c] = s
    real_rl = [n for n in rl_names if not n.startswith("placebo")]
    trial_srs = [M.sharpe(curves[n], periods=1) for n in real_rl]
    dsr = M.deflated_sharpe(curves["rl_primary"], len(real_rl), trial_srs)
    pbo = pbo_cscv(curves[real_rl + ["best_train_sleeve"]], n_splits=10) if len(real_rl) >= 2 else None
    comps = {b: paired_diff(curves["rl_primary"], curves[b]) for b in curves.columns
             if b.startswith("hold_call") or b in ("spy_shares", "best_train_sleeve", "placebo_shuffled_features")}
    wfe = {}
    for n in real_rl:
        is_ = np.mean([f["configs"][n]["is_log_growth"] for f in fold_log])
        oo = np.mean([f["configs"][n]["oos_log_growth"] for f in fold_log])
        wfe[n] = {"is_log_growth": float(is_), "oos_log_growth": float(oo), "efficiency": float(oo / is_) if is_ else float("nan")}
    picks = {n: pd.Series(a).value_counts(normalize=True).round(3).to_dict() for n, a in actions.items()}
    result = {"period": [str(curves.index[0].date()), str(curves.index[-1].date())], "table": table,
              "dsr_primary": dsr, "pbo": pbo, "comparisons": comps, "walk_forward": wfe,
              "bootstrap_sharpe_primary": block_bootstrap_sharpe(curves["rl_primary"]),
              "action_mix": picks, "folds": fold_log}
    (out / "results.json").write_text(json.dumps(result, indent=1, default=float))
    curves.to_csv(out / "oos_daily_returns.csv")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--sleeves", default="research/rl/sleeves")
    ap.add_argument("--out", default="research/rl")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    res = run_study(Path(a.data), Path(a.sleeves), Path(a.out), quick=a.quick)
    t = pd.DataFrame(res["table"]).T[["cagr", "sharpe", "max_drawdown", "log_growth", "final_usd_from_5k"]]
    print(t.sort_values("log_growth", ascending=False).round(3).to_string())
    print("DSR primary:", round(res["dsr_primary"], 3), "PBO:", res["pbo"])
    print(json.dumps(res["comparisons"], indent=1))


if __name__ == "__main__":
    main()
