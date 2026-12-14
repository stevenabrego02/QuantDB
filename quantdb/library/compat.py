"""Thin adapter between library strategies and the engine's Algorithm API.

All engine-specific attribute names live here, so if the engine renames a field
only this file changes. Accessors are tolerant: they try the documented name
first, then common alternatives.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Iterable

try:  # the real engine (quantdb package from the engine thread)
    from quantdb import Algorithm  # type: ignore
    HAVE_ENGINE = True
except Exception:  # pragma: no cover - fallback used until the engine is merged
    HAVE_ENGINE = False

    class Algorithm:  # minimal stand-in with the engine's documented surface
        def initialize(self) -> None: ...
        def on_data(self, data: Any) -> None: ...
        def on_end(self) -> None: ...
        def set_start_date(self, *a): ...
        def set_end_date(self, *a): ...
        def set_cash(self, *a): ...
        def add_equity(self, *a, **k): ...
        def add_option(self, *a, **k): ...
        def market_order(self, symbol, qty, tag: str = ""):
            raise NotImplementedError("needs the quantdb engine or the test harness")
        def log(self, msg: str) -> None:
            print(msg)
        def plot(self, chart: str, series: str, value: float) -> None: ...

MULTIPLIER = 100


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        if obj is None:
            return default
        v = getattr(obj, n, None)
        if v is None and isinstance(obj, dict):
            v = obj.get(n)
        if v is not None:
            return v() if callable(v) and n in ("mid",) else v
    return default


# ---- contracts ---------------------------------------------------------------

def c_symbol(c) -> str:
    """OCC-style string id, used as a dictionary key."""
    return str(_get(c, "symbol", "id"))

def c_tradable(c):
    """What the engine's market_order accepts: the OptionContract, not the quote."""
    return _get(c, "contract", default=c)

def find_quote(chain, contract):
    """Today's quote for a contract held from an earlier day (None if gone)."""
    getter = getattr(chain, "get", None)
    if callable(getter):
        try:
            q = getter(contract)
            if q is not None:
                return q
        except Exception:
            pass
    sym = c_symbol(contract)
    for q in chain_contracts(chain):
        if c_symbol(q) == sym:
            return q
    return None

def c_strike(c) -> float:
    return float(_get(c, "strike"))

def c_is_call(c) -> bool:
    r = _get(c, "right", "type", "option_type")
    return str(getattr(r, "name", getattr(r, "value", r))).lower().startswith("c")

def c_expiry(c) -> dt.date:
    e = _get(c, "expiry", "expiration")
    return e.date() if isinstance(e, dt.datetime) else e

def c_bid(c) -> float:
    return float(_get(c, "bid", default=0.0) or 0.0)

def c_ask(c) -> float:
    return float(_get(c, "ask", default=0.0) or 0.0)

def c_mid(c) -> float:
    b, a = c_bid(c), c_ask(c)
    if a > 0 and b >= 0:
        return 0.5 * (a + b)
    return float(_get(c, "mid", "last", "price", default=0.0) or 0.0)

def c_iv(c) -> float | None:
    v = _get(c, "iv", "implied_volatility")
    return float(v) if v is not None and v == v and v > 0 else None

def c_greek(c, name: str) -> float:
    v = _get(c, name)
    if v is None:
        g = _get(c, "greeks")
        v = _get(g, name)
    return float(v or 0.0)

def c_dte(c, today: dt.date) -> int:
    return (c_expiry(c) - today).days


# ---- chains ------------------------------------------------------------------

def chain_contracts(chain) -> list:
    if chain is None:
        return []
    cs = _get(chain, "contracts", "options", "quotes")
    if callable(cs):
        cs = cs()
    if cs is None:
        try:
            cs = list(chain)
        except TypeError:
            return []
    if isinstance(cs, dict):
        cs = list(cs.values())
    return list(cs)

def chain_underlying(chain, data=None, symbol: str | None = None) -> float | None:
    u = _get(chain, "underlying_price", "spot", "underlying_last")
    if u is None and data is not None and symbol is not None:
        u = bar_close(data, symbol)
    return float(u) if u is not None else None

def chain_expiries(chain) -> list[dt.date]:
    return sorted({c_expiry(c) for c in chain_contracts(chain)})


# ---- data slice ------------------------------------------------------------

def portfolio_greeks(algo) -> dict:
    fn = getattr(algo, "portfolio_greeks", None)
    if callable(fn):
        try:
            return dict(fn())
        except Exception:
            pass
    return {}


def get_chain(data, symbol: str):
    chains = _get(data, "chains", "option_chains")
    if chains is None:
        return None
    try:
        return chains.get(symbol)
    except AttributeError:
        return chains[symbol] if symbol in chains else None

def get_bar(data, symbol: str):
    bars = _get(data, "bars")
    if bars is None:
        return None
    try:
        return bars.get(symbol)
    except AttributeError:
        return bars[symbol] if symbol in bars else None

def bar_close(data, symbol: str) -> float | None:
    b = get_bar(data, symbol)
    v = _get(b, "close")
    return float(v) if v is not None else None

def bar_ohlc(data, symbol: str) -> tuple[float, float, float, float] | None:
    b = get_bar(data, symbol)
    if b is None:
        return None
    c = float(_get(b, "close"))
    o = float(_get(b, "open", default=c))
    h = float(_get(b, "high", default=max(o, c)))
    l = float(_get(b, "low", default=min(o, c)))
    return o, h, l, c

def current_date(algo, data=None) -> dt.date:
    t = _get(algo, "time", "now") or _get(data, "time")
    return t.date() if isinstance(t, dt.datetime) else t

def portfolio_value(algo) -> float:
    pf = _get(algo, "portfolio")
    v = _get(pf, "total_value", "total_portfolio_value", "equity", "value")
    return float(v) if v is not None else 0.0

def held(algo, symbol) -> float | None:
    """Engine-side quantity for a symbol or contract, or None if unknown."""
    if _get(algo, "portfolio") is None:
        return None
    return holding_qty(algo, symbol)


def holding_qty(algo, symbol) -> float:
    pf = _get(algo, "portfolio")
    if pf is None:
        return 0.0
    h = None
    try:
        h = pf[symbol]
    except Exception:
        h = _get(_get(pf, "holdings", "positions"), symbol)
    return float(_get(h, "quantity", "qty", default=0.0) or 0.0)


def iter_symbols(xs: Iterable[str] | str) -> list[str]:
    if isinstance(xs, str):
        return [s.strip().upper() for s in xs.split(",") if s.strip()]
    return [s.upper() for s in xs]


def marginal_margin(algo, legs: list) -> float | None:
    """Extra margin the engine would require for `legs` [(contract, qty)], or None."""
    pf = _get(algo, "portfolio")
    fn = getattr(pf, "margin_requirement", None)
    if not callable(fn):
        return None
    try:
        return float(fn(extra=legs)) - float(fn())
    except Exception:
        return None


def buying_power(algo) -> float | None:
    pf = _get(algo, "portfolio")
    fn = getattr(pf, "buying_power", None)
    try:
        return float(fn()) if callable(fn) else None
    except Exception:
        return None
