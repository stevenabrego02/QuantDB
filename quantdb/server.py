"""HTTP API for the web UI (FastAPI). Start with ``python -m quantdb serve``.

Routes follow docs/api.md (the contract shared with the web UI). Backtests run in a worker
thread; results are kept in memory and saved as JSON under ``QUANTDB_HOME`` (default ~/.quantdb).

WARNING: POST /api/backtests executes the submitted Python. Bind to localhost only.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import traceback
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .engine import BacktestCancelled
from .runner import DATASETS, make_sources, run_backtest

HOME = Path(os.environ.get("QUANTDB_HOME", Path.home() / ".quantdb"))
RUNS_DIR = HOME / "backtests"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = os.environ.get("QUANTDB_DATA_DIR")  # for the csv dataset

DEFAULT_SYMBOLS = ["SPY", "QQQ", "IWM", "DIA", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AMD",
                   "NFLX", "JPM", "XLF", "XLE", "GLD", "TLT", "SLV", "USO"]

app = FastAPI(title="QuantDB", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_runs: dict[str, dict] = {}
_lock = threading.Lock()


# ------------------------------------------------------------------ market data

@app.get("/api/health")
def health():
    from . import __version__
    return {"ok": True, "version": __version__, "engine": "quantdb"}


@app.get("/api/datasets")
def datasets():
    return [{"id": k, "name": k.capitalize(), "description": v} for k, v in DATASETS.items()]


@app.get("/api/brokers")
def brokers():
    from .execution import CommissionModel
    return [{"id": b, "description": (getattr(CommissionModel, b).__doc__ or "").strip()}
            for b in ("schwab", "ibkr", "tastytrade", "zero")]


@app.get("/api/symbols")
def symbols(q: str = ""):
    syms = set(DEFAULT_SYMBOLS)
    if DATA_DIR and Path(DATA_DIR).is_dir():
        syms |= {p.stem.upper() for p in Path(DATA_DIR).glob("*.csv") if not p.stem.endswith("_options")}
    q = q.upper()
    return sorted(s for s in syms if q in s)


def _bars(symbol: str, start: date, end: date, dataset: str):
    data, chains = make_sources(dataset, DATA_DIR)
    return data, chains, data.underlying_bars(symbol.upper(), start, end)


@app.get("/api/bars")
def bars(symbol: str, start: date, end: date, dataset: str = "synthetic"):
    try:
        _, _, bs = _bars(symbol, start, end, dataset)
    except Exception as e:
        raise HTTPException(400, str(e))
    return [{"t": b.time.isoformat(), "open": b.open, "high": b.high, "low": b.low, "close": b.close,
             "volume": b.volume} for b in bs]


def _chain(symbol: str, when: date, dataset: str):
    symbol = symbol.upper()
    try:
        _, chains, bs = _bars(symbol, when - timedelta(days=90), when, dataset)
    except Exception as e:
        raise HTTPException(400, str(e))
    if not bs:
        raise HTTPException(404, f"no price data for {symbol} on or before {when}")
    chains.prepare(symbol, bs)
    bar = bs[-1]
    chain = chains.option_chain(symbol, bar.time, bar.close)
    if chain is None:
        raise HTTPException(404, f"no option chain for {symbol} on {bar.time.date()}")
    for q in chain:
        q.ensure_greeks(0.04)
    return chain


@app.get("/api/expiries")
def expiries(symbol: str, date: date = Query(..., alias="date"), dataset: str = "synthetic"):
    chain = _chain(symbol, date, dataset)
    return [e.isoformat() for e in chain.expiries()]


@app.get("/api/chain")
def chain(symbol: str, date: date = Query(..., alias="date"), expiry: date | None = None, dataset: str = "synthetic"):
    ch = _chain(symbol, date, dataset)
    if expiry:
        ch = ch.for_expiry(expiry)
    rows = []
    for q in sorted(ch, key=lambda q: (q.expiry, q.strike, q.right.value)):
        g = q.greeks
        rows.append({
            "symbol": q.contract.symbol.replace(" ", ""), "expiry": q.expiry.isoformat(), "strike": q.strike,
            "type": "call" if q.contract.is_call else "put", "bid": q.bid, "ask": q.ask, "mid": round(q.mid, 4),
            "last": q.last, "volume": q.volume, "open_interest": q.open_interest,
            "iv": round(q.iv, 6) if q.iv else None,
            "delta": round(g.delta, 6) if g else None, "gamma": round(g.gamma, 6) if g else None,
            "theta": round(g.theta, 6) if g else None, "vega": round(g.vega, 6) if g else None,
        })
    return {"symbol": ch.underlying, "date": ch.time.date().isoformat(), "underlying_price": ch.underlying_price,
            "rows": rows}


# ------------------------------------------------------------------ backtests

class BacktestRequest(BaseModel):
    name: str = "Backtest"
    code: str
    start: date | None = None
    end: date | None = None
    cash: float | None = None
    symbols: list[str] = Field(default_factory=list)  # informational; the strategy subscribes itself
    dataset: str = "synthetic"
    fees: float | None = None  # per option contract
    slippage: float | None = None  # 0 = mid, 1 = cross the spread
    parameters: dict = Field(default_factory=dict)  # read with Algorithm.get_parameter
    broker: str | None = None  # fee preset: schwab (default), ibkr, tastytrade, zero
    settlement: str | None = None  # close (default: never exercise), physical, cash
    margin: str | None = None  # cash (default) or portfolio


def _summary(run: dict) -> dict:
    return {k: run.get(k) for k in ("id", "name", "status", "progress", "created_at", "finished_at", "dataset",
                                    "start", "end", "error")} | {"stats": (run.get("result") or {}).get("stats")}


def _worker(run_id: str, req: BacktestRequest) -> None:
    run = _runs[run_id]

    def progress(p: float) -> None:
        run["progress"] = round(p, 4)

    try:
        res = run_backtest(code=req.code, dataset=req.dataset, start=req.start, end=req.end, cash=req.cash,
                           fees=req.fees, parameters=req.parameters, broker=req.broker, settlement=req.settlement, margin=req.margin, slippage=req.slippage, data_dir=DATA_DIR, progress=progress,
                           should_stop=lambda: run.get("cancel_requested", False))
        run["result"] = res.to_dict()
        run["html"] = res.to_html()
        run["status"] = "completed"
        run["progress"] = 1.0
    except BacktestCancelled:
        run["status"] = "cancelled"
    except Exception as e:
        run["status"] = "failed"
        run["error"] = f"{type(e).__name__}: {e}"
        run["traceback"] = traceback.format_exc()
    run["finished_at"] = datetime.now().isoformat(timespec="seconds")
    (RUNS_DIR / f"{run_id}.json").write_text(json.dumps({k: v for k, v in run.items() if k != "html"}))


@app.post("/api/backtests")
def create_backtest(req: BacktestRequest):
    if req.dataset not in DATASETS:
        raise HTTPException(400, f"unknown dataset {req.dataset}")
    run_id = uuid.uuid4().hex[:12]
    with _lock:
        _runs[run_id] = {"id": run_id, "name": req.name, "status": "running", "progress": 0.0,
                         "created_at": datetime.now().isoformat(timespec="seconds"), "dataset": req.dataset,
                         "start": req.start.isoformat() if req.start else None,
                         "end": req.end.isoformat() if req.end else None, "code": req.code}
    threading.Thread(target=_worker, args=(run_id, req), daemon=True).start()
    return {"id": run_id}


def _load_saved() -> None:
    for p in RUNS_DIR.glob("*.json"):
        rid = p.stem
        if rid not in _runs:
            try:
                _runs[rid] = json.loads(p.read_text())
            except Exception:
                pass


@app.get("/api/backtests")
def list_backtests():
    _load_saved()
    return sorted((_summary(r) for r in _runs.values()), key=lambda r: r["created_at"] or "", reverse=True)


def _get(run_id: str) -> dict:
    _load_saved()
    run = _runs.get(run_id)
    if not run:
        raise HTTPException(404, "backtest not found")
    return run


@app.get("/api/backtests/{run_id}")
def get_backtest(run_id: str):
    run = _get(run_id)
    res = run.get("result") or {}
    return _summary(run) | {
        "code": run.get("code"), "traceback": run.get("traceback"),
        "equity": res.get("equity", []), "trades": res.get("trades", []), "orders": res.get("orders", []),
        "greeks": res.get("greeks", []), "logs": res.get("logs", []), "charts": res.get("charts", {}),
        "open_positions": res.get("open_positions", []), "runtime_seconds": res.get("runtime_seconds"),
    }


@app.get("/api/backtests/{run_id}/report", response_class=HTMLResponse)
def backtest_report(run_id: str):
    run = _get(run_id)
    if "html" not in run:
        raise HTTPException(404, "report not available")
    return run["html"]


@app.post("/api/backtests/{run_id}/cancel")
def cancel_backtest(run_id: str):
    run = _get(run_id)
    if run.get("status") == "running":
        run["cancel_requested"] = True
    return _summary(run)


@app.delete("/api/backtests/{run_id}")
def delete_backtest(run_id: str):
    _get(run_id)
    _runs.pop(run_id, None)
    (RUNS_DIR / f"{run_id}.json").unlink(missing_ok=True)
    from . import __version__
    return {"ok": True, "version": __version__, "engine": "quantdb"}


@app.get("/api/backtests/{run_id}/stream")
async def stream_backtest(run_id: str):
    """Server-sent events: {status, progress} until the run finishes."""
    _get(run_id)

    async def events():
        last = None
        while True:
            run = _runs.get(run_id, {})
            cur = {"status": run.get("status"), "progress": run.get("progress"), "error": run.get("error")}
            if cur != last:
                yield f"data: {json.dumps(cur)}\n\n"
                last = cur
            if cur["status"] != "running":
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(events(), media_type="text/event-stream")
