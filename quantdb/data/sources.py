"""Data sources.

A source supplies underlying daily bars and, optionally, option chains.

* ``CSVSource``      - your own files (any vendor, incl. free dumps).
* ``YahooSource``    - free daily underlying bars via ``yfinance`` (optional dependency).
                       Yahoo has no historical option chains, so pair it with a chain model.
* ``DoltHubOptionsSource`` - free historical end-of-day option chains from the public
                       DoltHub ``post-no-preference/options`` database (GUESS: schema as
                       documented there in 2024; verify before relying on it).
* ``SyntheticChainSource`` - builds chains from underlying prices with Black-Scholes and a
                       realized-vol based IV surface. Free and always available, but it is a
                       model, not market data.
"""
from __future__ import annotations

import csv
import json
import math
import random
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from datetime import date, datetime, time, timedelta
from pathlib import Path

from ..greeks import bs_greeks
from ..instruments import OptionContract, OptionRight
from .models import Bar, OptionChain, OptionQuote


def _parse_date(v: str) -> datetime:
    v = v.strip()
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%m/%d/%Y", "%Y%m%d"):
        try:
            return datetime.strptime(v[:19] if "T" in v or ":" in v else v, fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(v)


def _close_time(d: date) -> datetime:
    return datetime.combine(d, time(16, 0))


class DataSource(ABC):
    @abstractmethod
    def underlying_bars(self, symbol: str, start: date, end: date) -> list[Bar]:
        ...

    def option_chain(self, symbol: str, when: datetime, underlying_price: float) -> OptionChain | None:
        return None


class ChainSource(ABC):
    @abstractmethod
    def option_chain(self, symbol: str, when: datetime, underlying_price: float) -> OptionChain | None:
        ...

    def prepare(self, symbol: str, bars: list[Bar]) -> None:
        """Called once with the underlying history before the backtest starts."""


# --------------------------------------------------------------------------- underlying

class CSVSource(DataSource):
    """Daily bars from ``<folder>/<SYMBOL>.csv`` with columns date,open,high,low,close[,volume]
    (header names are case-insensitive; ``adj close`` is used for close when present and
    ``use_adjusted`` is true)."""

    def __init__(self, folder: str | Path, use_adjusted: bool = False):
        self.folder = Path(folder)
        self.use_adjusted = use_adjusted

    def underlying_bars(self, symbol: str, start: date, end: date) -> list[Bar]:
        path = self.folder / f"{symbol.upper()}.csv"
        bars = []
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                r = {k.strip().lower(): v for k, v in row.items() if k}
                dt = _parse_date(r["date"])
                if not (start <= dt.date() <= end):
                    continue
                close = float(r["adj close"]) if self.use_adjusted and r.get("adj close") else float(r["close"])
                bars.append(Bar(_close_time(dt.date()), float(r["open"]), float(r["high"]), float(r["low"]),
                                close, float(r.get("volume") or 0)))
        bars.sort(key=lambda b: b.time)
        return bars


class YahooSource(DataSource):
    """Free daily bars from Yahoo Finance through the ``yfinance`` package."""

    def underlying_bars(self, symbol: str, start: date, end: date) -> list[Bar]:
        try:
            import yfinance as yf
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install yfinance to use YahooSource") from e
        df = yf.download(symbol, start=start, end=end + timedelta(days=1), auto_adjust=False, progress=False)
        if hasattr(df.columns, "levels") and df.columns.nlevels > 1:
            df.columns = df.columns.get_level_values(0)
        return [Bar(_close_time(idx.date()), float(r["Open"]), float(r["High"]), float(r["Low"]),
                    float(r["Close"]), float(r["Volume"])) for idx, r in df.iterrows()]


class GBMSource(DataSource):
    """Geometric Brownian motion prices: for tests and offline demos only."""

    def __init__(self, s0: float = 100.0, mu: float = 0.07, sigma: float = 0.2, seed: int = 7):
        self.s0, self.mu, self.sigma, self.seed = s0, mu, sigma, seed

    def underlying_bars(self, symbol: str, start: date, end: date) -> list[Bar]:
        rng = random.Random(f"{self.seed}-{symbol}")
        s, d, bars, dt = self.s0, start, [], 1 / 252
        while d <= end:
            if d.weekday() < 5:
                o = s
                s *= math.exp((self.mu - 0.5 * self.sigma ** 2) * dt + self.sigma * math.sqrt(dt) * rng.gauss(0, 1))
                hi, lo = max(o, s) * (1 + abs(rng.gauss(0, 0.003))), min(o, s) * (1 - abs(rng.gauss(0, 0.003)))
                bars.append(Bar(_close_time(d), o, hi, lo, s, 1e6))
            d += timedelta(days=1)
        return bars


# --------------------------------------------------------------------------- chains

def third_friday(y: int, m: int) -> date:
    d = date(y, m, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)


class SyntheticChainSource(ChainSource):
    """Model option chains priced off the underlying.

    IV surface (GUESS, tune to taste):
      base IV  = trailing realized vol (``lookback`` days) * ``vol_premium``, floored at ``min_iv``
      skew     = base * (1 - ``skew`` * ln(K/S) / sqrt(T))  -> puts richer than calls
    Bid/ask   = theo -/+ half spread, spread = max(``min_spread``, ``spread_pct`` * theo)
    Expiries  = Fridays up to ``weekly_days`` out plus monthly third Fridays up to ``max_days``.
    """

    def __init__(self, rate: float = 0.04, div_yield: float = 0.0, lookback: int = 20,
                 vol_premium: float = 1.15, min_iv: float = 0.08, skew: float = 0.25,
                 spread_pct: float = 0.03, min_spread: float = 0.02, strike_range: float = 0.25,
                 weekly_days: int = 45, max_days: int = 120, strike_step: float | None = None):
        self.rate, self.div_yield = rate, div_yield
        self.lookback, self.vol_premium, self.min_iv, self.skew = lookback, vol_premium, min_iv, skew
        self.spread_pct, self.min_spread = spread_pct, min_spread
        self.strike_range, self.weekly_days, self.max_days = strike_range, weekly_days, max_days
        self.strike_step = strike_step
        self._vol: dict[tuple[str, date], float] = {}

    def prepare(self, symbol: str, bars: list[Bar]) -> None:
        rets = []
        for prev, cur in zip(bars, bars[1:]):
            rets.append(math.log(cur.close / prev.close))
            window = rets[-self.lookback:]
            if len(window) >= 5:
                m = sum(window) / len(window)
                var = sum((x - m) ** 2 for x in window) / (len(window) - 1)
                self._vol[(symbol, cur.time.date())] = math.sqrt(var * 252)

    def base_iv(self, symbol: str, d: date) -> float:
        rv = self._vol.get((symbol, d), 0.2)
        return max(rv * self.vol_premium, self.min_iv)

    def iv_for(self, symbol: str, d: date, spot: float, strike: float, t: float) -> float:
        base = self.base_iv(symbol, d)
        iv = base * (1 - self.skew * math.log(strike / spot) / math.sqrt(max(t, 1 / 365)))
        return min(max(iv, base * 0.5), base * 3)

    def _step(self, spot: float) -> float:
        if self.strike_step:
            return self.strike_step
        return 0.5 if spot < 25 else 1.0 if spot < 200 else 5.0

    def expiries(self, today: date) -> list[date]:
        out = set()
        d = today + timedelta(days=(4 - today.weekday()) % 7)
        while (d - today).days <= self.weekly_days:
            out.add(d)
            d += timedelta(days=7)
        y, m = today.year, today.month
        for _ in range(6):
            tf = third_friday(y, m)
            if 0 <= (tf - today).days <= self.max_days:
                out.add(tf)
            m += 1
            if m > 12:
                y, m = y + 1, 1
        return sorted(out)

    def quote(self, contract: OptionContract, when: datetime, spot: float) -> OptionQuote:
        d = when.date()
        t = max((contract.expiry - d).days, 0) / 365.0
        iv = self.iv_for(contract.underlying, d, spot, contract.strike, t)
        g = bs_greeks(spot, contract.strike, t, self.rate, iv, contract.is_call, self.div_yield)
        half = 0.5 * max(self.min_spread, self.spread_pct * g.price)
        bid = max(round(g.price - half, 2), 0.0)
        ask = round(max(g.price + half, 0.01), 2)
        return OptionQuote(contract, bid, ask, spot, when, iv=iv, greeks=g)

    def option_chain(self, symbol: str, when: datetime, underlying_price: float) -> OptionChain:
        step = self._step(underlying_price)
        lo = math.floor(underlying_price * (1 - self.strike_range) / step) * step
        hi = math.ceil(underlying_price * (1 + self.strike_range) / step) * step
        strikes = [round(lo + i * step, 4) for i in range(int(round((hi - lo) / step)) + 1)]
        quotes = []
        for exp in self.expiries(when.date()):
            for k in strikes:
                for right in (OptionRight.CALL, OptionRight.PUT):
                    quotes.append(self.quote(OptionContract(symbol, exp, k, right), when, underlying_price))
        return OptionChain(symbol, underlying_price, when, quotes)


class CSVChainSource(ChainSource):
    """End-of-day chains from CSV files ``<folder>/<SYMBOL>_options.csv`` (one file) with columns:
    date, expiration, strike, right (C/P/call/put), bid, ask
    and optional: last, volume, open_interest, iv, delta, gamma, theta, vega, rho.
    Missing IV/Greeks are computed from the mid price.
    """

    def __init__(self, folder: str | Path, rate: float = 0.04, div_yield: float = 0.0):
        self.folder = Path(folder)
        self.rate, self.div_yield = rate, div_yield
        self._rows: dict[tuple[str, date], list[dict]] = {}
        self._loaded: set[str] = set()

    def _load(self, symbol: str) -> None:
        if symbol in self._loaded:
            return
        self._loaded.add(symbol)
        path = self.folder / f"{symbol.upper()}_options.csv"
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                r = {k.strip().lower(): v for k, v in row.items() if k}
                self._rows.setdefault((symbol, _parse_date(r["date"]).date()), []).append(r)

    def option_chain(self, symbol: str, when: datetime, underlying_price: float) -> OptionChain | None:
        self._load(symbol)
        rows = self._rows.get((symbol, when.date()))
        if not rows:
            return None
        return OptionChain(symbol, underlying_price, when, [
            row_to_quote(symbol, r, when, underlying_price, self.rate, self.div_yield) for r in rows])


def row_to_quote(symbol: str, r: dict, when: datetime, spot: float, rate: float, q: float) -> OptionQuote:
    from ..greeks import Greeks

    right = OptionRight.CALL if str(r.get("right") or r.get("call_put") or "").strip().upper()[:1] == "C" else OptionRight.PUT
    contract = OptionContract(symbol, _parse_date(str(r.get("expiration") or r.get("expiry"))).date(),
                              float(r["strike"]), right)

    def f(key):
        v = r.get(key)
        return float(v) if v not in (None, "", "null") else None

    iv = f("iv") or f("vol")
    greeks = None
    if f("delta") is not None and f("gamma") is not None:
        bid, ask = f("bid") or 0.0, f("ask") or 0.0
        greeks = Greeks(0.5 * (bid + ask), f("delta"), f("gamma"), f("theta") or 0.0, f("vega") or 0.0, f("rho") or 0.0)
    quote = OptionQuote(contract, f("bid") or 0.0, f("ask") or 0.0, spot, when, last=f("last"),
                        volume=f("volume") or 0.0, open_interest=f("open_interest") or 0.0, iv=iv, greeks=greeks)
    quote.ensure_greeks(rate, q)
    return quote


class DoltHubOptionsSource(ChainSource):
    """Free end-of-day US equity option chains from DoltHub's public SQL API.

    GUESS (unverified from this environment): database ``post-no-preference/options``,
    table ``option_chain`` with columns date, act_symbol, expiration, strike, call_put,
    bid, ask, vol, delta, gamma, theta, vega, rho. Coverage is roughly 2019 onward and
    not every day/strike is present. Results are cached on disk.
    """

    API = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"

    def __init__(self, cache_dir: str | Path = ".quantdb_cache/dolthub", rate: float = 0.04, div_yield: float = 0.0,
                 max_dte: int = 120):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.rate, self.div_yield, self.max_dte = rate, div_yield, max_dte

    def _query(self, sql: str) -> list[dict]:
        url = f"{self.API}?q={urllib.parse.quote(sql)}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = json.load(resp)
        return data.get("rows", [])

    def option_chain(self, symbol: str, when: datetime, underlying_price: float) -> OptionChain | None:
        d = when.date()
        path = self.cache / f"{symbol}_{d:%Y%m%d}.json"
        if path.exists():
            rows = json.loads(path.read_text())
        else:
            sql = (f"SELECT * FROM option_chain WHERE act_symbol = '{symbol.upper()}' AND date = '{d:%Y-%m-%d}' "
                   f"AND expiration <= '{d + timedelta(days=self.max_dte):%Y-%m-%d}'")
            rows = self._query(sql)
            path.write_text(json.dumps(rows))
        if not rows:
            return None
        return OptionChain(symbol, underlying_price, when, [
            row_to_quote(symbol, r, when, underlying_price, self.rate, self.div_yield) for r in rows])
