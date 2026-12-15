"""Option chains priced from real implied-volatility indexes (VIX, VIX9D, VXN).

Free historical SPY/QQQ option quotes are hard to get (DoltHub has SPY end-of-day only, no QQQ, and
no intraday), so this source rebuilds a chain every step from the day's *real* volatility indexes
with the model calibrated in ``quantdb.research.holding_period`` (479 real SPY quotes, 2019-2026):

* ATM IV = ``atm_ratio`` x vol index (SPY: 0.85 x VIX; QQQ: 0.87 x VXN, QQQ is less certain).
* Term structure: variance-interpolated between the 9-day index (VIX9D; QQQ uses VXN x VIX9D/VIX)
  and the 30-day index, flat beyond 30 days (no free 3-month index history is loaded).
* Skew: IV = ATM x (1 - skew x ln(K/S) / sqrt(T)).
* 0DTE at the open: IV = ``intraday`` x 9-day index for the rest of the session (VIX1D median).
* Bid/ask: the median real SPY spread (about $0.03-0.05), see ``half_spread``.
* Strikes span 3.5 standard deviations: $1 apart to 14 days, $5 beyond (real SPY lists more).
* Expiries are real trading days: daily from ``daily_since`` (Mon/Wed/Fri before), Fridays out to
  ``weekly_days``, third-Friday monthlies out to ``max_days``. Holidays move to the prior day.

Prices at the open use the vol index's open when the file has one, else the prior close.
Everything is plain Python (no numpy), like the engine. Because the vol risk premium lives in the
real VIX history, strategies that buy options pay it here, as they would in the market.
"""
from __future__ import annotations

import bisect
import csv
import math
from datetime import date, datetime, timedelta
from pathlib import Path

from ..greeks import bs_greeks
from ..instruments import OptionContract, OptionRight
from .models import Bar, OptionChain, OptionQuote
from .sources import ChainSource

SETTINGS = {
    "SPY": dict(vol_index="VIX", atm_ratio=0.85, skew=1.4, div=0.013, intraday=0.65),
    "QQQ": dict(vol_index="VXN", atm_ratio=0.87, skew=1.4, div=0.006, intraday=0.69),
}


def half_spread(mid: float, dte: float) -> float:
    """Half the bid/ask of a SPY option: matches the median DoltHub SPY spread 2019-2026."""
    full = 0.01 + 0.004 * mid + (0.01 if dte > 20 else 0.0)
    return min(max(full, 0.01), 0.25) / 2


def _read(path: Path) -> dict[date, tuple[float, float]]:
    """{date: (open, close)}; open falls back to close."""
    out: dict[date, tuple[float, float]] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            r = {k.strip().lower(): v for k, v in row.items() if k}
            try:
                d = date.fromisoformat(r["date"][:10])
                c = float(r["close"])
            except (KeyError, ValueError):
                continue
            o = float(r.get("open") or c)
            out[d] = (o, c)
    return out


class _Series:
    def __init__(self, data: dict[date, tuple[float, float]]):
        self.dates = sorted(data)
        self.data = data

    def at(self, d: date, session: str = "close") -> float | None:
        """Value known at ``session`` on ``d``: today's open/close, else the latest earlier close."""
        if d in self.data:
            o, c = self.data[d]
            if session == "open":
                return o if o != c else self.prev_close(d)
            return c
        return self.prev_close(d)

    def prev_close(self, d: date) -> float | None:
        i = bisect.bisect_left(self.dates, d)
        return self.data[self.dates[i - 1]][1] if i > 0 else None


class VixChainSource(ChainSource):
    def __init__(self, folder: str | Path, rate: float | None = None, daily_since: date = date(2022, 11, 14),
                 daily_days: int = 7, weekly_days: int = 63, max_days: int = 120,
                 sd_range: float = 3.5, far_pct: float = 0.30, far_step: float = 5.0, near_days: int = 14,
                 min_days: int = 0):
        folder = Path(folder)
        self.series = {name: _Series(_read(folder / f"{name}.csv"))
                       for name in ("VIX", "VIX9D", "VXN", "IRX") if (folder / f"{name}.csv").exists()}
        if "VIX" not in self.series:
            raise FileNotFoundError(f"{folder}/VIX.csv is required")
        self.fixed_rate = rate
        self.daily_since, self.daily_days = daily_since, daily_days
        self.weekly_days, self.max_days, self.min_days = weekly_days, max_days, min_days
        self.sd_range, self.far_pct, self.far_step, self.near_days = sd_range, far_pct, far_step, near_days
        self._ratio_median = self._median_9d_ratio()

    # ----------------------------------------------------------------- inputs
    def _median_9d_ratio(self) -> float:
        v9, v = self.series.get("VIX9D"), self.series["VIX"]
        if not v9:
            return 0.95
        xs = sorted(v9.data[d][1] / v.data[d][1] for d in v9.dates if d in v.data and v.data[d][1])
        return xs[len(xs) // 2] if xs else 0.95

    def rate(self, d: date) -> float:
        if self.fixed_rate is not None:
            return self.fixed_rate
        irx = self.series.get("IRX")
        x = irx.at(d) if irx else None
        return x / 100 if x is not None else 0.02

    def vols(self, symbol: str, d: date, session: str = "close") -> tuple[float, float, dict] | None:
        """(9-day ATM IV, 30-day ATM IV, settings) for ``symbol`` at ``session`` on ``d``."""
        st = SETTINGS.get(symbol.upper(), SETTINGS["SPY"])
        idx = self.series.get(st["vol_index"]) or self.series["VIX"]
        v30 = idx.at(d, session)
        vix = self.series["VIX"].at(d, session)
        if not v30 or not vix:
            return None
        v9s = self.series.get("VIX9D")
        v9 = v9s.at(d, session) if v9s else None
        ratio = (v9 / vix) if v9 else self._ratio_median
        return v30 * ratio / 100 * st["atm_ratio"], v30 / 100 * st["atm_ratio"], st

    @staticmethod
    def atm_for(dte: float, v9: float, v30: float) -> float:
        if dte <= 9:
            return v9
        if dte >= 30:
            return v30
        w = (dte - 9) / 21
        return math.sqrt(max((1 - w) * v9 * v9 * 9 + w * v30 * v30 * 30, 1e-8) / dte)

    # ----------------------------------------------------------------- expiries
    def expiries(self, today: date) -> list[date]:
        from ..signals.calendar import is_trading_day, monthly_opex, prev_trading_day

        out = set()
        for i in range(0, self.daily_days + 1):
            d = today + timedelta(days=i)
            if d.weekday() < 5 and (d >= self.daily_since or d.weekday() in (0, 2, 4)) and is_trading_day(d):
                out.add(d)
        d = today + timedelta(days=(4 - today.weekday()) % 7)
        while (d - today).days <= self.weekly_days:
            out.add(d if is_trading_day(d) else prev_trading_day(d))
            d += timedelta(days=7)
        y, m = today.year, today.month
        for _ in range(16):
            e = monthly_opex(y, m)
            if (e - today).days <= self.max_days:
                out.add(e)
            m += 1
            if m > 12:
                y, m = y + 1, 1
        return sorted(e for e in out if self.min_days <= (e - today).days <= self.max_days and e >= today)

    def strikes(self, spot: float, days: int = 30, atm: float = 0.2) -> list[float]:
        """Strikes within ``sd_range`` standard deviations of spot (at least 2%, at most ``far_pct``):
        $1 apart out to ``near_days`` days to expiry, ``far_step`` apart beyond (fewer quotes, faster)."""
        sd = atm * math.sqrt(max(days, 1) / 365)
        width = min(max(self.sd_range * sd, 0.02), self.far_pct)
        step = 1.0 if days <= self.near_days or spot < 100 else self.far_step
        lo = math.floor(spot * (1 - width) / step) * step
        hi = math.ceil(spot * (1 + width) / step) * step
        return [lo + i * step for i in range(int(round((hi - lo) / step)) + 1)]

    # ----------------------------------------------------------------- pricing
    def quote(self, contract: OptionContract, when: datetime, spot: float, vols=None) -> OptionQuote | None:
        d = when.date()
        session = "open" if when.hour < 12 else "close"
        vols = vols or self.vols(contract.underlying, d, session)
        if vols is None:
            return None
        v9, v30, st = vols
        days = (contract.expiry - d).days
        if days < 0:
            return None
        if days == 0:
            # rest of the session in trading-year units; ~10 minutes left at the close
            t = (1 / 252) if session == "open" else (10 / (60 * 6.5)) / 252
            atm = v9 / st["atm_ratio"] * st["intraday"]   # 0DTE IV = intraday x raw 9-day index
        else:
            t = (days + (0.27 if session == "open" else 0.0)) / 365
            atm = self.atm_for(days, v9, v30)
        k = contract.strike
        iv = atm * (1 - st["skew"] * math.log(k / spot) / math.sqrt(max(t, 1 / 365)))
        iv = min(max(iv, 0.4 * atm), 3 * atm)
        g = bs_greeks(spot, k, t, self.rate(d), iv, contract.is_call, st["div"])
        mid = g.price
        if mid < 0.005:
            return OptionQuote(contract, 0.0, 0.01, spot, when, iv=iv, greeks=g)
        h = half_spread(mid, days)
        bid = max(round(mid - h, 2), 0.0)
        ask = round(max(mid + h, 0.01), 2)
        return OptionQuote(contract, bid, ask, spot, when, iv=iv, greeks=g)

    def option_chain(self, symbol: str, when: datetime, underlying_price: float) -> OptionChain | None:
        d = when.date()
        session = "open" if when.hour < 12 else "close"
        vols = self.vols(symbol, d, session)
        if vols is None:
            return None
        quotes = []
        for exp in self.expiries(d):
            days = (exp - d).days
            for k in self.strikes(underlying_price, days, self.atm_for(days, vols[0], vols[1])):
                for right in (OptionRight.CALL, OptionRight.PUT):
                    q = self.quote(OptionContract(symbol, exp, k, right), when, underlying_price, vols)
                    if q is not None:
                        quotes.append(q)
        return OptionChain(symbol, underlying_price, when, quotes)

    def prepare(self, symbol: str, bars: list[Bar]) -> None:
        pass
