"""Backtest the systematic strategy library on real SPY/QQQ prices with in-sample tuning and
out-of-sample checks.

    python -m quantdb.research.strategy_backtest --data holding-period/data --out research/strategies

Method
------
* Engine: the normal QuantDB engine, Schwab fees ($0.65/contract each way plus regulatory fees),
  fills at the ask when buying and at the bid when selling (``slippage=1.0``), options always sold
  before expiry (``settlement="close"``).
* Prices: real daily SPY/QQQ bars; option chains rebuilt each day from the real VIX, VIX9D and VXN
  with the calibrated model in ``quantdb.data.vix_chain`` (no free QQQ option history exists to check it).
* Each strategy has a handful of variants (``VARIANTS``). Every variant runs once over the whole
  period (2017 is warm-up for 252-day signals); trades are split by entry date:
  in-sample (IS) before ``--split`` (default 2023-01-01) and out-of-sample (OOS) after.
* The variant is picked on IS only, by expected log growth per year at half-Kelly (the project's
  objective). OOS numbers for that variant are the honest estimate. The deflated Sharpe ratio of the
  IS pick (Bailey & Lopez de Prado 2014) says how likely it beat luck given all variants tried.
* Per-trade returns are on the premium paid (debit plus opening fees), so they are scale free; the
  $5K sizing uses today's cost of one unit (median recent debit) and the Kelly math from
  ``quantdb.research.holding_period.sizing``.
* Measurement runs use $100K so one-contract trades always fit; the returns per trade do not depend
  on that. Whether a $5K account can afford one unit is reported separately.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SPLIT = dt.date(2023, 1, 1)
START = dt.date(2017, 1, 3)

# Variants searched per strategy: small on purpose (fewer trials, less overfitting).
VARIANTS: dict[str, list[dict]] = {
    "momentum": [{}, {"direction": "long"}, {"direction": "long", "lookback": 126},
                 {"direction": "long", "structure": "debit_spread"}, {"direction": "long", "lookback": 63, "skip": 0},
                 {"direction": "always_long", "_baseline": True}],
    "mean_reversion": [{}, {"structure": "long_option"}, {"entry_low": 5.0}, {"signal": "zscore"},
                       {"direction": "both"}],
    "overnight_drift": [{}, {"long_delta": 0.85}, {"structure": "debit_spread"}, {"trend_ma": 0},
                        {"max_iv_pct": 0.5}],
    "calendar_spread": [{}, {"min_term_ratio": 0.8}, {"structure": "diagonal"}, {"option_type": "put"},
                        {"min_term_ratio": 1.0}],
    "dealer_gamma": [{}, {"mode": "follow"}, {"mode": "fade"}, {"min_gap": 0.006}, {"max_dte": 2}],
    "tail_hedge": [{}, {"put_delta": 0.05}, {"target_dte": 60, "max_iv_pct": 0.5}, {"profit_take": 6.0}],
    "vix_regime": [{}, {"risk_off": "put"}, {"structure": "debit_spread"}, {"contango_max": 0.85}],
    "seasonality": [{}, {"windows": "month_end"}, {"windows": "opex"}, {"windows": "pre_fomc"},
                    {"structure": "debit_spread"}],
    "spy_qqq_stat_arb": [{}, {"entry_z": 1.5}, {"lookback": 120}, {"structure": "debit_spread"}],
}
AFFORDABLE = 0.35   # a $5K account can buy one unit if it costs at most this share of equity
MEASURE = {"premium_mode": "debit_only", "risk_per_trade": 0.02, "min_one_max_pct": 0.35, "max_contracts": 10}


def _run(job: tuple) -> dict:
    name, symbol, idx, overrides, data_dir, end, cache = job
    path = Path(cache) / f"{name}_{symbol}_{idx}.json"
    if path.exists():
        return json.loads(path.read_text())
    import quantdb.library as L
    from quantdb import run_backtest
    from quantdb.data.sources import CSVSource
    from quantdb.data.vix_chain import VixChainSource

    cls = L.REGISTRY[name]
    params = {**MEASURE, **{k: v for k, v in overrides.items() if not k.startswith("_")}}
    if name != "spy_qqq_stat_arb":
        params["symbol"] = symbol
    params = {k: v for k, v in params.items() if k in cls.all_params()}
    if name in ("tail_hedge",):
        params.pop("risk_per_trade", None)   # its own small budget is the point
    cls = cls.with_params(**params)
    lo, hi = cls().option_window()
    res = run_backtest(cls, start=START, end=end, cash=100_000, slippage=1.0, settlement="close",
                       data=CSVSource(data_dir), chains=VixChainSource(data_dir, max_days=hi + 5))
    trades = extract_trades(res)
    out = {"name": name, "symbol": symbol, "variant": idx, "overrides": overrides, "trades": trades,
           "errors": [l["message"] for l in res.logs if l["level"] == "error"][:5]}
    path.write_text(json.dumps(out))
    return out


def extract_trades(res) -> list[dict]:
    """Round trips with their premium paid, from the engine's trades and opening orders.
    Pair trades (tags with '#') are merged into one trade."""
    orders = {o.id: o for o in res.orders}
    rows = []
    for t in res.trades:
        o = orders.get(t.group)
        if o is None or not o.fills:
            continue
        debit = sum(f.quantity * f.price * 100 for f in o.fills)
        fees = sum(f.fee for f in o.fills)
        units = min(abs(f.quantity) for f in o.fills)
        spot = None
        rows.append({"tag": t.tag, "entry": t.entry_time.date().isoformat(), "exit": t.exit_time.date().isoformat(),
                     "entry_time": t.entry_time.isoformat(), "pnl": t.pnl, "basis": debit + fees,
                     "units": units, "legs": len(o.fills), "spot": spot})
    merged: dict[str, dict] = {}
    out = []
    for r in rows:
        if "#" in r["tag"]:
            m = merged.setdefault(r["tag"], {**r, "pnl": 0.0, "basis": 0.0, "units": r["units"], "legs": 0})
            m["pnl"] += r["pnl"]
            m["basis"] += r["basis"]
            m["legs"] += r["legs"]
            m["exit"] = max(m["exit"], r["exit"])
            m["units"] = min(m["units"], r["units"])
        else:
            out.append(r)
    out += list(merged.values())
    for r in out:
        r["ret"] = r["pnl"] / r["basis"] if r["basis"] > 0 else 0.0
        r["unit_cost"] = r["basis"] / max(r["units"], 1)
    return sorted(out, key=lambda r: r["entry_time"])


# ----------------------------------------------------------------------------- statistics

def _years(trades, lo: dt.date, hi: dt.date) -> float:
    return max((hi - lo).days / 365.25, 0.25)


def stats(trades: list[dict], years: float) -> dict:
    from .holding_period import boot_ci, kelly_fraction, growth_rate
    if not trades:
        return {"n": 0}
    r = np.array([t["ret"] for t in trades])
    pnl_unit = np.array([t["pnl"] / max(t["units"], 1) for t in trades])
    hold = [(dt.date.fromisoformat(t["exit"]) - dt.date.fromisoformat(t["entry"])).days for t in trades]
    k = kelly_fraction(r)
    n_year = len(r) / years
    lo, hi = boot_ci(r)
    return {
        "n": int(len(r)), "trades_per_year": n_year,
        "ev_ret": float(r.mean()), "ev_ret_ci": [lo, hi], "median_ret": float(np.median(r)),
        "ev_usd_per_unit": float(pnl_unit.mean()), "win_rate": float((r > 0).mean()),
        "max_loss_ret": float(r.min()), "max_loss_usd_per_unit": float(pnl_unit.min()),
        "best_ret": float(r.max()), "avg_hold_days": float(np.mean(hold)),
        "unit_cost_median": float(np.median([t["unit_cost"] for t in trades])),
        "kelly": k, "log_growth_half_kelly_per_year": growth_rate(r, 0.5 * k) * n_year if k > 0 else 0.0,
        "sharpe_per_trade": float(r.mean() / r.std(ddof=1)) if len(r) > 2 and r.std(ddof=1) > 0 else 0.0,
    }


def evaluate(results: list[dict], split: dt.date, end: dt.date) -> dict:
    """Pick each strategy/symbol's variant on IS, score it OOS."""
    import pandas as pd
    from quantdb.optimize.metrics import deflated_sharpe
    from .holding_period import sizing

    is_years = _years(None, START + dt.timedelta(days=365), split)   # first year is signal warm-up
    oos_years = _years(None, split, end)
    groups: dict[tuple, list[dict]] = {}
    for res in results:
        groups.setdefault((res["name"], res["symbol"]), []).append(res)
    report = {}
    for (name, sym), runs in sorted(groups.items()):
        scored = []
        for res in sorted(runs, key=lambda r: r["variant"]):
            tr = res["trades"]
            is_t = [t for t in tr if dt.date.fromisoformat(t["entry"]) < split]
            oos_t = [t for t in tr if dt.date.fromisoformat(t["entry"]) >= split]
            recent = [t for t in tr if dt.date.fromisoformat(t["entry"]) >= end - dt.timedelta(days=400)] or tr
            scored.append({"variant": res["variant"], "overrides": res["overrides"], "errors": res["errors"],
                           "baseline": bool(res["overrides"].get("_baseline")),
                           "unit_cost_today": float(np.median([t["unit_cost"] for t in recent])) if recent else None,
                           "is": stats(is_t, is_years), "oos": stats(oos_t, oos_years),
                           "_is_r": [t["ret"] for t in is_t], "_oos": oos_t, "_all": tr})
        candidates = [s for s in scored if not s["baseline"]]
        eligible = [s for s in candidates if s["is"].get("n", 0) >= 10] or candidates

        def key(s):
            i = s["is"]
            return (i.get("log_growth_half_kelly_per_year", 0.0), i.get("ev_ret", -9))
        best = max(eligible, key=key)
        cheap = [s for s in eligible if s["unit_cost_today"] and s["unit_cost_today"] <= AFFORDABLE * 5000]
        afford = max(cheap, key=key) if cheap else None
        trial_sr = [s["is"].get("sharpe_per_trade", 0.0) for s in candidates if s["is"].get("n", 0) > 2]
        dsr = deflated_sharpe(pd.Series(best["_is_r"]), n_trials=len(candidates), trial_sharpes=trial_sr) \
            if len(best["_is_r"]) > 5 else None
        oos_r = np.array([t["ret"] for t in best["_oos"]])
        recent = [t for t in best["_all"] if dt.date.fromisoformat(t["entry"]) >= end - dt.timedelta(days=400)]
        unit_cost = float(np.median([t["unit_cost"] for t in (recent or best["_all"])])) if best["_all"] else 0.0
        size = sizing(oos_r, best["oos"].get("trades_per_year", 0), unit_cost) if len(oos_r) >= 5 else None
        report[f"{name}:{sym}"] = {
            "name": name, "symbol": sym, "chosen": best["overrides"], "chosen_variant": best["variant"],
            "deflated_sharpe_is": dsr, "is": best["is"], "oos": best["oos"], "sizing_5k": size,
            "unit_cost_today": unit_cost, "unit_cost_pct_of_5k": unit_cost / 5000 if unit_cost else None,
            "affordable": None if afford is None else {"variant": afford["variant"], "overrides": afford["overrides"],
                                                       "unit_cost_today": afford["unit_cost_today"], "is": afford["is"],
                                                       "oos": afford["oos"]},
            "baselines": [{"overrides": s["overrides"], "is": s["is"], "oos": s["oos"]} for s in scored if s["baseline"]],
            "variants": [{k: v for k, v in s.items() if not k.startswith("_")} for s in scored],
        }
    return report


# ----------------------------------------------------------------------------- report

NOTES = {
    "tail_hedge": "far out-of-the-money puts (5-10 delta) are outside the model's calibration (25-50 delta), and "
                  "the model scales put IV with VIX one-for-one, so it likely underprices these puts when bought and "
                  "overstates their crash-day gains. Treat its returns as an upper bound until checked on real quotes.",
    "dealer_gamma": "uses a moving-average/IV proxy for dealer gamma (no historical open interest) and only the open "
                    "and close of each day (no intraday path, stops not modelled).",
    "calendar_spread": "the model's vol curve is flat beyond 30 days, so back-month IV moves are understated.",
    "QQQ": "all QQQ option prices come from VXN with SPY's calibration; no real QQQ quotes were available to check.",
    "momentum, vix_regime, seasonality, overnight_drift": "all buy calls, so 2023-2026 bull-market drift helps them; "
                    "compare with the always-hold-a-call benchmark.",
}


def verdict(row: dict) -> str:
    o, s = row["oos"], row["sizing_5k"]
    if o.get("n", 0) < 5:
        return "too few OOS trades"
    lo = o["ev_ret_ci"][0]
    if s and s["edge_proven"]:
        return "edge held OOS (check vs benchmark)"
    if o["ev_ret"] > 0 and row["is"].get("ev_ret", 0) > 0:
        return "positive both periods, not proven"
    if o["ev_ret"] > 0:
        return "positive OOS only"
    return "no edge"


def to_markdown(report: dict, split: dt.date, end: dt.date) -> str:
    pct = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:+.1f}%"
    usd = lambda x: "n/a" if x is None else f"${x:,.0f}"
    share = lambda x: "n/a" if x is None else f"{x * 100:.0f}%"
    lines = [
        "# New strategy backtests (SPY and QQQ)", "",
        f"In-sample {START.year + 1}-{split.year - 1} (variant chosen here), out-of-sample {split.isoformat()} to "
        f"{end.isoformat()}. Schwab fees, buy at ask / sell at bid, always sold before expiry. Option prices are "
        "modelled from real VIX/VIX9D/VXN (see quantdb/data/vix_chain.py); QQQ is less certain than SPY.", "",
        "EV and max loss are per trade as a share of the premium paid; $ figures are per one unit "
        "(one contract, or one spread / calendar / pair) at the prices when traded.", "",
        "| Strategy | Sym | Chosen variant | IS trades | IS EV | OOS trades | OOS EV (95% CI) | OOS win | OOS max loss | OOS EV $/unit | DSR (IS) | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report.values():
        i, o = row["is"], row["oos"]
        ch = ", ".join(f"{k}={v}" for k, v in row["chosen"].items()) or "defaults"
        ci = f"{pct(o.get('ev_ret'))} ({pct(o['ev_ret_ci'][0])} to {pct(o['ev_ret_ci'][1])})" if o.get("n") else "n/a"
        dsr = f"{row['deflated_sharpe_is']:.2f}" if row["deflated_sharpe_is"] is not None else "n/a"
        lines.append(f"| {row['name']} | {row['symbol']} | {ch} | {i.get('n', 0)} | {pct(i.get('ev_ret'))} | {o.get('n', 0)} | {ci} | "
                     f"{pct(o.get('win_rate'))} | {pct(o.get('max_loss_ret'))} | {usd(o.get('ev_usd_per_unit'))} | {dsr} | {verdict(row)} |")
    lines += ["", "## Sizing for a $5,000 account", "",
              "Half-Kelly is from OOS trade returns. Recommended real-money size is 0 unless the OOS 95% interval "
              "of EV is above zero (then the smaller of half-Kelly and the 25th-percentile bootstrap Kelly).", "",
              "| Strategy | Sym | One unit today | % of $5K | Kelly | Half-Kelly $ at risk | Contracts at half-Kelly | Recommended |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in report.values():
        s = row["sizing_5k"]
        if not s:
            lines.append(f"| {row['name']} | {row['symbol']} | {usd(row['unit_cost_today'])} | {share(row['unit_cost_pct_of_5k'])} | n/a | n/a | n/a | paper trade |")
            continue
        hk = s["half_kelly"]
        if s["recommended_fraction"] == 0:
            rec = "paper trade"
        elif s["recommended"]["contracts_at_5k"] == 0:
            rec = f"edge held, but 1 unit is above the {usd(s['recommended']['risk_per_trade'])} size: paper trade or a cheaper variant"
        else:
            rec = f"{usd(s['recommended']['risk_per_trade'])} ({s['recommended']['contracts_at_5k']} units)"
        lines.append(f"| {row['name']} | {row['symbol']} | {usd(row['unit_cost_today'])} | {share(row['unit_cost_pct_of_5k'])} | "
                     f"{s['kelly']:.2f} | {usd(hk['risk_per_trade'])} | {hk['contracts_at_5k']} | {rec} |")
    lines += ["", f"## Best variant a $5K account can afford (one unit at most {AFFORDABLE:.0%} of equity)", "",
              "Chosen on in-sample growth among variants whose recent unit cost fits; out-of-sample shown.", "",
              "| Strategy | Sym | Variant | One unit today | OOS trades | OOS EV (95% CI) | OOS win | OOS max loss |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in report.values():
        a = row.get("affordable")
        if not a:
            lines.append(f"| {row['name']} | {row['symbol']} | none fits | | | | | |")
            continue
        o = a["oos"]
        ch = ", ".join(f"{k}={v}" for k, v in a["overrides"].items()) or "defaults"
        ci = f"{pct(o.get('ev_ret'))} ({pct(o['ev_ret_ci'][0])} to {pct(o['ev_ret_ci'][1])})" if o.get("n") else "n/a"
        lines.append(f"| {row['name']} | {row['symbol']} | {ch} | {usd(a['unit_cost_today'])} | {o.get('n', 0)} | {ci} | "
                     f"{pct(o.get('win_rate'))} | {pct(o.get('max_loss_ret'))} |")
    base = [(row["symbol"], b) for row in report.values() for b in row.get("baselines", [])]
    if base:
        lines += ["", "## Benchmark: always hold a call (no signal)", "",
                  "The momentum strategy with the signal switched off (60-day, 0.60-delta call, rolled monthly). "
                  "A signal only adds value if it beats this; 2023-2026 was a strong bull market.", "",
                  "| Sym | IS trades | IS EV | OOS trades | OOS EV (95% CI) | OOS win |", "| --- | --- | --- | --- | --- | --- |"]
        for sym, b in base:
            i, o = b["is"], b["oos"]
            ci = f"{pct(o.get('ev_ret'))} ({pct(o['ev_ret_ci'][0])} to {pct(o['ev_ret_ci'][1])})" if o.get("n") else "n/a"
            lines.append(f"| {sym} | {i.get('n', 0)} | {pct(i.get('ev_ret'))} | {o.get('n', 0)} | {ci} | {pct(o.get('win_rate'))} |")
    lines += ["", "## Reliability notes", ""] + [f"* **{k}**: {v}" for k, v in NOTES.items()]
    lines += ["", "## Every variant", "", "| Strategy | Sym | Variant | IS n | IS EV | IS growth/yr (half-Kelly) | OOS n | OOS EV | OOS win |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in report.values():
        for v in row["variants"]:
            ch = ", ".join(f"{k}={x}" for k, x in v["overrides"].items()) or "defaults"
            mark = " (chosen)" if v["variant"] == row["chosen_variant"] else ""
            i, o = v["is"], v["oos"]
            lines.append(f"| {row['name']} | {row['symbol']} | {ch}{mark} | {i.get('n', 0)} | {pct(i.get('ev_ret'))} | "
                         f"{pct(i.get('log_growth_half_kelly_per_year'))} | {o.get('n', 0)} | {pct(o.get('ev_ret'))} | {pct(o.get('win_rate'))} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="Folder with SPY.csv, QQQ.csv, VIX.csv, VIX9D.csv, VXN.csv, IRX.csv")
    ap.add_argument("--out", default="research/strategies")
    ap.add_argument("--split", default=SPLIT.isoformat())
    ap.add_argument("--end", default=None)
    ap.add_argument("--only", default="", help="Comma-separated strategy names")
    ap.add_argument("--symbols", default="SPY,QQQ")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args(argv)
    out = Path(a.out)
    cache = out / "runs"
    cache.mkdir(parents=True, exist_ok=True)
    data = str(Path(a.data).resolve())
    if a.end:
        end = dt.date.fromisoformat(a.end)
    else:
        import csv
        with open(Path(data) / "SPY.csv") as fh:
            end = max(dt.date.fromisoformat(r["date"][:10]) for r in csv.DictReader(fh))
    split = dt.date.fromisoformat(a.split)
    names = [n for n in VARIANTS if not a.only or n in a.only.split(",")]
    jobs = []
    for n in names:
        for sym in (["PAIR"] if n == "spy_qqq_stat_arb" else a.symbols.split(",")):
            for i, ov in enumerate(VARIANTS[n]):
                jobs.append((n, sym, i, ov, data, end, str(cache)))
    with ProcessPoolExecutor(a.workers) as ex:
        results = []
        for r in ex.map(_run, jobs):
            results.append(r)
            print(f"done {r['name']} {r['symbol']} v{r['variant']}: {len(r['trades'])} trades", flush=True)
    report = evaluate(results, split, end)
    (out / "results.json").write_text(json.dumps(report, indent=1, default=float))
    (out / "REPORT.md").write_text(to_markdown(report, split, end))
    print(to_markdown(report, split, end))


if __name__ == "__main__":
    main()
