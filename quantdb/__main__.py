"""Command line: python -m quantdb run examples/iron_condor.py --dataset synthetic --html report.html"""
from __future__ import annotations

import argparse
from datetime import date

from .runner import DATASETS, run_backtest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="quantdb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a backtest")
    r.add_argument("strategy", help="path to a .py file defining an Algorithm subclass")
    r.add_argument("--dataset", default="synthetic", choices=list(DATASETS))
    r.add_argument("--data-dir")
    r.add_argument("--start", type=date.fromisoformat)
    r.add_argument("--end", type=date.fromisoformat)
    r.add_argument("--cash", type=float)
    r.add_argument("--fee", type=float, help="commission per option contract")
    r.add_argument("--slippage", type=float, help="0 = fill at mid, 1 = cross the spread")
    r.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                   help="strategy parameter for get_parameter (repeatable)")
    r.add_argument("--broker", choices=["schwab", "ibkr", "tastytrade", "zero"], help="fee preset (default schwab)")
    r.add_argument("--settlement", choices=["close", "physical", "cash"], help="what happens at expiry")
    r.add_argument("--margin", choices=["cash", "portfolio"], help="margin model (default cash)")
    r.add_argument("--html", help="write an HTML report here")
    r.add_argument("--json", help="write full results as JSON here")
    s = sub.add_parser("serve", help="start the HTTP API for the web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    from .live.cli import add_parser as add_live_parser
    add_live_parser(sub)
    f = sub.add_parser("fetch", help="download DoltHub option chains for SPY/QQQ into the local store")
    f.add_argument("--start", type=date.fromisoformat, required=True)
    f.add_argument("--end", type=date.fromisoformat, default=date.today())
    f.add_argument("--symbols", nargs="*", help="default: SPY QQQ")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        res = run_backtest(a.strategy, dataset=a.dataset, start=a.start, end=a.end, cash=a.cash,
                           fees=a.fee, slippage=a.slippage, data_dir=a.data_dir, broker=a.broker, settlement=a.settlement, margin=a.margin,
                           parameters=dict(p.split("=", 1) for p in a.param))
        print(res.summary())
        if a.html:
            res.to_html(a.html)
            print(f"report: {a.html}")
        if a.json:
            res.to_json(a.json)
    elif a.cmd == "live":
        from .live.cli import run as run_live
        run_live(a)
    elif a.cmd == "fetch":
        from .data.sources import DoltHubOptionsSource
        src = DoltHubOptionsSource()
        n = src.fetch(a.start, a.end, tuple(a.symbols) if a.symbols else None,
                      progress=lambda s, d, i, k: print(f"\r{s} {d} ({i}/{k})", end="", flush=True))
        print(f"\nstored {n:,} option rows in {src.store}")
    elif a.cmd == "serve":
        import uvicorn
        uvicorn.run("quantdb.server:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
