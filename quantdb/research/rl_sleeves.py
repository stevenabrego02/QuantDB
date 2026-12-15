"""Daily equity curves ("sleeves") of every systematic strategy variant, sized for a $5K account.

Each sleeve is a full engine backtest on real SPY/QQQ bars with option chains rebuilt from
VIX/VIX9D/VXN (``quantdb.data.vix_chain``): Schwab fees, buy at the ask and sell at the bid,
always sold before expiry, ``small_account`` sizing (debit only, at most 10% at risk, or one
contract when it costs at most 35% of equity), starting with $5,000. The RL allocator then
chooses which sleeve to run.

    python -m quantdb.research.rl_sleeves --data data --cache research/rl/sleeves --workers 4
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

START = dt.date(2017, 1, 3)
CASH = 5_000


def jobs(end: dt.date) -> list[tuple]:
    from .strategy_backtest import VARIANTS
    out = []
    for name, variants in VARIANTS.items():
        symbols = ["PAIR"] if name == "spy_qqq_stat_arb" else ["SPY", "QQQ"]
        for sym in symbols:
            for i, ov in enumerate(variants):
                out.append((name, sym, i, ov, end))
    return out


def sleeve_id(name: str, sym: str, idx: int, ov: dict) -> str:
    if ov.get("_baseline"):
        return f"hold_call_{sym}"
    return f"{name}_{sym}_v{idx}"


def run_one(job: tuple, data_dir: str, cache: str) -> str:
    name, sym, idx, ov, end = job
    sid = sleeve_id(name, sym, idx, ov)
    path = Path(cache) / f"{sid}.json"
    if path.exists():
        return sid
    import quantdb.library as L
    from quantdb import run_backtest
    from quantdb.data.sources import CSVSource
    from quantdb.data.vix_chain import VixChainSource

    cls = L.REGISTRY[name]
    params = {k: v for k, v in ov.items() if not k.startswith("_")}
    if name != "spy_qqq_stat_arb":
        params["symbol"] = sym
    params = {k: v for k, v in params.items() if k in cls.all_params()}
    mode = params.pop("mode", None)  # small_account's own first argument is also called "mode"
    cls = L.small_account(cls, **params)
    if mode is not None:
        cls = cls.with_params(mode=mode)
    lo, hi = cls().option_window()
    res = run_backtest(cls, start=START, end=end, cash=CASH, slippage=1.0, settlement="close",
                       data=CSVSource(data_dir), chains=VixChainSource(data_dir, max_days=hi + 5))
    out = {"id": sid, "name": name, "symbol": sym, "variant": idx, "overrides": ov,
           "times": [t.date().isoformat() for t in res.times], "equity": [float(e) for e in res.equity],
           "trades": len(res.trades), "fees": float(res.stats.get("fees", 0.0))}
    path.write_text(json.dumps(out))
    return sid


def _star(args):
    try:
        return run_one(*args)
    except Exception as e:  # keep the other sleeves going
        return f"FAILED {args[0][:3]}: {e!r}"


def load_sleeves(cache: str):
    """dates x sleeves DataFrame of daily returns, and a dict of metadata."""
    import pandas as pd
    cols, meta = {}, {}
    for p in sorted(Path(cache).glob("*.json")):
        d = json.loads(p.read_text())
        eq = pd.Series(d["equity"], index=pd.to_datetime(d["times"]))
        eq = eq.groupby(eq.index.normalize()).last()
        cols[d["id"]] = eq.pct_change().fillna(0.0)
        meta[d["id"]] = {k: d[k] for k in ("name", "symbol", "variant", "overrides", "trades", "fees")}
    return pd.DataFrame(cols).fillna(0.0).sort_index(), meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache", default="research/rl/sleeves")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--end", default="2026-12-11")
    a = ap.parse_args(argv)
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    js = jobs(dt.date.fromisoformat(a.end))
    with ProcessPoolExecutor(a.workers) as ex:
        for i, sid in enumerate(ex.map(_star, [(j, a.data, a.cache) for j in js])):
            print(f"[{i + 1}/{len(js)}] {sid}", flush=True)


if __name__ == "__main__":
    main()
