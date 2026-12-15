"""Systematic long-premium strategies for SPY and QQQ: price, calendar and regime signals.

All of them buy to open and sell to close (debit trades only: long options, debit verticals,
calendars and diagonals whose short leg is covered), so they fit a ~$5K Schwab account.

Public basis (the ideas are public; whether they survive option spreads and theta is what the
backtests in ``quantdb.research.strategy_backtest`` measure):

* Time-series momentum: Moskowitz, Ooi & Pedersen (2012), "Time series momentum".
* Short-term mean reversion: Connors & Alvarez (2008) RSI(2); Lo & MacKinlay (1990).
* Overnight drift: Cliff, Cooper & Gulen (2008); Lou, Polk & Skouras (2019), "A tug of war".
* Calendar / diagonal spreads: Vasquez (2017), "Equity volatility term structures and the
  cross-section of option returns" (sell the rich front, own the cheaper back).
* Dealer gamma: Barbon & Buraschi (2021), "Gamma fragility"; Baltussen, Da, Lammers & Martens
  (2021), "Hedging demand and market intraday momentum".
* Tail hedging / VIX regime: Israelov (2019) "Pathetic protection"; term-structure inversion as
  a risk-off signal (Simon & Campasano 2014, "The VIX futures basis").
* Seasonality: Ariel (1987) and McConnell & Xu (2008) turn of the month; Lucca & Moench (2015)
  pre-FOMC drift; Stivers & Sun (2013) option-expiration week.
* SPY vs QQQ stat arb: Gatev, Goetzmann & Rouwenhorst (2006), "Pairs trading".
"""
from __future__ import annotations

import datetime as dt
import itertools
import math

from .. import compat as C
from .. import signals as S
from ..base import LibraryStrategy, Position
from ..params import Param
from .long_premium import SMALL_ACCOUNT

_pair_ids = itertools.count(1)

LONG = {
    **SMALL_ACCOUNT,
    "premium_mode": Param("debit_only", kind="choice", choices=["any", "debit_only", "long_only"], tunable=False,
                          description="Guard rail: net-debit trades with covered short legs only (long options, "
                                      "debit spreads, calendars)"),
    "max_positions": Param(1, 1, 5, kind="int", step=1, description="Concurrent open positions"),
}

STRUCTURE = Param("long_option", kind="choice", choices=["long_option", "debit_spread"],
                  description="Buy a single call/put, or a debit vertical (cheaper, capped upside)")


def rsi(closes: list[float], n: int = 2) -> float | None:
    """Wilder RSI over the whole series (enough history makes the seed irrelevant)."""
    if len(closes) < n + 10:
        return None
    up = dn = 0.0
    a = 1.0 / n
    for x, y in zip(closes, closes[1:]):
        d = y - x
        up = (1 - a) * up + a * max(d, 0.0)
        dn = (1 - a) * dn + a * max(-d, 0.0)
    if dn <= 1e-12:
        return 100.0
    return 100.0 - 100.0 / (1.0 + up / dn)


def next_tday(d: dt.date) -> dt.date:
    """First trading day strictly after ``d``."""
    from ...signals.calendar import next_trading_day
    return next_trading_day(d + dt.timedelta(days=1))


def prev_tday(d: dt.date) -> dt.date:
    """Last trading day strictly before ``d``."""
    from ...signals.calendar import prev_trading_day
    return prev_trading_day(d - dt.timedelta(days=1))


def sma(xs, n: int) -> float | None:
    xs = list(xs)
    return sum(xs[-n:]) / n if n > 0 and len(xs) >= n else None


class SystematicBase(LibraryStrategy):
    """Shared helpers: implied-vol regime from the chain, and debit entries on any underlying."""

    PREMIUM = "long"

    def setup(self) -> None:
        self.iv_hist = S.RollingStat(252)
        self.reg: dict = {}

    def signal_update(self, data) -> None:
        self.reg = self.regime(self.underlyings()[0])
        self.iv_hist.add(self.reg.get("iv30"))

    def regime(self, sym: str) -> dict:
        """ATM IV at 9 and 30 days, their ratio (above 1 = inverted) and the 1-year IV percentile."""
        chain = C.get_chain(self.data, sym)
        spot = C.chain_underlying(chain, self.data, sym) if chain is not None else None
        if chain is None or not spot:
            return {}
        pts = S.term_points(chain, spot, self.today, max_dte=70)
        iv9, iv30 = S.constant_maturity(pts, 9), S.constant_maturity(pts, 30)
        out = {"iv9": iv9, "iv30": iv30}
        if iv9 and iv30:
            out["term"] = iv9 / iv30
            out["iv_pct"] = self.iv_hist.percentile(iv30)
        return out

    # ------------------------------------------------------------------ entries
    def sym_spot(self, sym: str) -> float | None:
        chain = C.get_chain(self.data, sym)
        return (C.chain_underlying(chain, self.data, sym) if chain is not None else None) or C.bar_close(self.data, sym)

    def pick_delta(self, chain, expiry, delta: float, spot: float):
        cs = [q for q in self.quotes(chain, expiry, delta > 0) if self.liquid(q)]
        if not cs:
            return None
        return min(cs, key=lambda q: abs(S.contract_delta(q, spot, self.today) - delta))

    def directional_legs(self, sym: str, direction: int, expiry: dt.date, delta: float,
                         structure: str = "long_option", width_pct: float = 0.02):
        """(legs, debit per unit in $) for a bullish (+1) or bearish (-1) debit trade."""
        chain, spot = C.get_chain(self.data, sym), self.sym_spot(sym)
        if chain is None or not spot:
            return None, 0.0
        call = direction > 0
        buy = self.pick_delta(chain, expiry, delta if call else -delta, spot)
        if buy is None:
            return None, 0.0
        legs = [(buy, 1)]
        debit = C.c_ask(buy)
        if structure == "debit_spread":
            k = C.c_strike(buy) + (spot * width_pct if call else -spot * width_pct)
            sell = self.by_strike(chain, expiry, k, call)
            if sell is None or C.c_strike(sell) == C.c_strike(buy):
                return None, 0.0
            legs.append((sell, -1))
            debit -= C.c_bid(sell)
        debit *= C.MULTIPLIER
        return (legs, debit) if debit > 0 else (None, 0.0)

    def buy_directional(self, direction: int, *, sym: str | None = None, target_dte: int, delta: float,
                        structure: str = "long_option", width_pct: float = 0.02, lo: int | None = None,
                        hi: int | None = None, size_mult: float = 1.0, meta: dict | None = None,
                        tag: str | None = None) -> Position | None:
        sym = sym or self.underlyings()[0]
        chain = C.get_chain(self.data, sym)
        if chain is None or size_mult <= 0:
            return None
        exp = self.pick_expiry(chain, target_dte, lo=lo, hi=hi) if target_dte > 0 else \
            next((e for e in sorted(C.chain_expiries(chain)) if e >= self.today and (hi is None or (e - self.today).days <= hi)), None)
        if exp is None:
            return None
        legs, debit = self.directional_legs(sym, direction, exp, delta, structure, width_pct)
        if not legs:
            return None
        units = self.contracts_for(debit / size_mult)
        return self.open_position(tag or self.NAME, legs, units, max_loss_per_unit=debit, underlying=sym,
                                  meta={"dir": direction, **(meta or {})})


# ============================================================================ 1. momentum

class TimeSeriesMomentum(SystematicBase):
    NAME = "momentum"
    STYLE = "trend following"
    DESCRIPTION = ("Time-series momentum: buy calls when the past `lookback` return (skipping the last "
                   "`skip` days) is positive and strong enough versus its volatility, puts when negative; "
                   "re-checked monthly, sold on a signal flip.")
    FEASIBILITY = ("Fully feasible on daily data. The edge is the trend; long options pay for it with theta "
                   "and the volatility risk premium, so a long-dated, in-the-money call keeps more of it.")
    PARAMS = {
        **LONG,
        "lookback": Param(252, 21, 300, kind="int", step=21, description="Trend lookback (trading days)"),
        "skip": Param(21, 0, 42, kind="int", step=1, description="Most recent days left out (short-term reversal)"),
        "min_strength": Param(0.0, 0.0, 2.0, description="Trade only if |return| / (vol x sqrt(years)) is at least this"),
        "direction": Param("both", kind="choice", choices=["both", "long", "short", "always_long"],
                           description="Trade up trends, down trends or both (always_long: ignore the signal and "
                                       "always hold a call; the benchmark the signal must beat)"),
        "structure": STRUCTURE,
        "long_delta": Param(0.60, 0.30, 0.85, description="Delta of the bought option"),
        "width_pct": Param(0.04, 0.01, 0.10, description="Debit spread width as a fraction of spot"),
        "target_dte": Param(60, 21, 120, kind="int", step=1, description="Target days to expiry"),
        "exit_dte": Param(21, 3, 45, kind="int", step=1, description="Sell when this close to expiry"),
        "entry_every_days": Param(21, 1, 63, kind="int", step=1, description="Days between signal checks / entries"),
        "profit_take": Param(1.0, 0.2, 3.0, description="Sell at this profit as a fraction of the debit"),
        "stop_loss": Param(0.5, 0.2, 1.0, description="Sell after losing this fraction of the debit"),
    }

    def option_window(self):
        return (0, 130)

    def trend(self) -> int:
        if self.p.direction == "always_long":
            return 1
        c = list(self.hist[self.underlyings()[0]].c)
        n, k = int(self.p.lookback), int(self.p.skip)
        if len(c) < n + 1:
            return 0
        end = c[-1 - k] if k else c[-1]
        ret = math.log(end / c[-1 - n])
        rets = S._logret(c[-(n + 1):])
        vol = math.sqrt(S._var(rets) * 252) or 1e-9
        strength = abs(ret) / (vol * math.sqrt((n - k) / 252))
        if strength < self.p.min_strength:
            return 0
        return 1 if ret > 0 else -1

    def maybe_enter(self, data) -> bool:
        d = self.trend()
        if d == 0 or (self.p.direction == "long" and d < 0) or (self.p.direction == "short" and d > 0):
            return False
        if any(p.meta.get("dir") == d for p in self.book):
            return False
        return self.buy_directional(d, target_dte=self.p.target_dte, delta=self.p.long_delta,
                                    structure=self.p.structure, width_pct=self.p.width_pct,
                                    lo=self.p.exit_dte + 10) is not None

    def should_exit(self, pos: Position) -> str | None:
        t = self.trend()
        return "signal_flip" if t and t == -pos.meta.get("dir", 0) else None


# ============================================================================ 2. mean reversion

class MeanReversion(SystematicBase):
    NAME = "mean_reversion"
    STYLE = "mean reversion"
    DESCRIPTION = ("Fade short-term overreactions: after a sharp drop (RSI(2) below `entry_low` or a "
                   "5-day return z-score below -`entry_z`) in an up-trend, buy a short-dated call debit "
                   "spread; mirror for puts. Sell when the bounce comes (RSI back above `exit_level`) or "
                   "after `max_hold_days`.")
    FEASIBILITY = ("Feasible on daily data with entries at the close. Holds are a few days, so the spread "
                   "and theta matter a lot: debit spreads keep the cost down.")
    PARAMS = {
        **LONG,
        "signal": Param("rsi2", kind="choice", choices=["rsi2", "zscore"], description="Oversold/overbought measure"),
        "entry_low": Param(10.0, 2.0, 30.0, description="RSI(2) at or below this is oversold (buy calls)"),
        "entry_high": Param(90.0, 70.0, 98.0, description="RSI(2) at or above this is overbought (buy puts)"),
        "exit_level": Param(65.0, 40.0, 90.0, description="Sell longs when RSI(2) rises above this (shorts: 100 minus it)"),
        "entry_z": Param(2.0, 1.0, 3.5, description="zscore signal: |5-day return z| needed (60-day window)"),
        "trend_ma": Param(200, 0, 250, kind="int", step=10, description="Only buy dips above this MA / sell rips below it (0 = off)"),
        "direction": Param("long", kind="choice", choices=["both", "long", "short"], description="Buy dips, sell rips or both"),
        "structure": Param("debit_spread", kind="choice", choices=["long_option", "debit_spread"],
                           description="Buy a single call/put, or a debit vertical"),
        "long_delta": Param(0.50, 0.30, 0.80, description="Delta of the bought option"),
        "width_pct": Param(0.015, 0.005, 0.05, description="Debit spread width as a fraction of spot"),
        "target_dte": Param(14, 5, 45, kind="int", step=1, description="Target days to expiry"),
        "exit_dte": Param(2, 0, 10, kind="int", step=1, description="Sell when this close to expiry"),
        "max_hold_days": Param(7, 1, 20, kind="int", step=1, description="Sell after this many calendar days"),
        "entry_every_days": Param(1, 1, 10, kind="int", step=1, description="Minimum days between entries"),
        "profit_take": Param(0.8, 0.2, 3.0, description="Sell at this profit as a fraction of the debit"),
        "stop_loss": Param(0.6, 0.2, 1.0, description="Sell after losing this fraction of the debit"),
    }

    def option_window(self):
        return (0, 60)

    def score(self) -> tuple[float | None, int]:
        """(raw value, side): side +1 oversold (buy calls), -1 overbought (buy puts), 0 none."""
        c = list(self.hist[self.underlyings()[0]].c)
        ma = sma(c, self.p.trend_ma) if self.p.trend_ma else None
        if self.p.trend_ma and ma is None:
            return None, 0
        if self.p.signal == "rsi2":
            r = rsi(c[-60:], 2)
            if r is None:
                return None, 0
            side = 1 if r <= self.p.entry_low else -1 if r >= self.p.entry_high else 0
            val = r
        else:
            if len(c) < 66:
                return None, 0
            r5 = [math.log(b / a) for a, b in zip(c[-66:-5], c[-61:])]
            sd = math.sqrt(S._var(r5)) or 1e-9
            val = (math.log(c[-1] / c[-6]) - S._mean(r5)) / sd
            side = 1 if val <= -self.p.entry_z else -1 if val >= self.p.entry_z else 0
        if ma is not None and side:
            if side > 0 and c[-1] < ma or side < 0 and c[-1] > ma:
                side = 0
        return val, side

    def maybe_enter(self, data) -> bool:
        _, side = self.score()
        if side == 0 or (self.p.direction == "long" and side < 0) or (self.p.direction == "short" and side > 0):
            return False
        if any(p.meta.get("dir") == side for p in self.book):
            return False
        return self.buy_directional(side, target_dte=self.p.target_dte, delta=self.p.long_delta,
                                    structure=self.p.structure, width_pct=self.p.width_pct,
                                    lo=max(self.p.exit_dte + self.p.max_hold_days // 2, 3)) is not None

    def should_exit(self, pos: Position) -> str | None:
        if (self.today - pos.entry_date).days >= self.p.max_hold_days:
            return "max_hold"
        c = list(self.hist[self.underlyings()[0]].c)
        d = pos.meta.get("dir", 0)
        if self.p.signal == "rsi2":
            r = rsi(c[-60:], 2)
            if r is not None and (d > 0 and r >= self.p.exit_level or d < 0 and r <= 100 - self.p.exit_level):
                return "reverted"
        else:
            val, _ = self.score()
            if val is not None and (d > 0 and val >= 0 or d < 0 and val <= 0):
                return "reverted"
        return None


# ============================================================================ 3. overnight drift

class OvernightDrift(SystematicBase):
    NAME = "overnight_drift"
    STYLE = "calendar anomaly, intraday"
    TRADE_AT_OPEN = True
    DESCRIPTION = ("Hold from the close to the next open, when most of SPY's long-run gain has come: buy a "
                   "short-dated call at the close and sell it at the next open. Weekend and holiday gaps "
                   "are skipped by default (more theta for one session).")
    FEASIBILITY = ("Needs open prices (the engine's trade_at_open step). The drift is about 0.03-0.05% a "
                   "night on SPY, smaller than two option spreads, so a long call needs a big edge from "
                   "filters to pay; this strategy exists to measure that honestly.")
    PARAMS = {
        **LONG,
        "structure": STRUCTURE,
        "long_delta": Param(0.60, 0.30, 0.90, description="Delta of the bought call (deeper = less theta per $ of delta)"),
        "width_pct": Param(0.01, 0.003, 0.05, description="Debit spread width as a fraction of spot"),
        "target_dte": Param(7, 1, 45, kind="int", step=1, description="Target days to expiry"),
        "trend_ma": Param(50, 0, 250, kind="int", step=10, description="Only hold overnight above this MA (0 = always)"),
        "max_iv_pct": Param(1.0, 0.1, 1.0, description="Skip when 30-day IV is above this 1-year percentile"),
        "skip_weekends": Param(True, kind="bool", description="No entries before weekends and holidays"),
        "entry_every_days": Param(1, 1, 1, kind="int", tunable=False, description="Every day"),
        "exit_dte": Param(0, 0, 0, kind="int", tunable=False, description="Exit is at the next open"),
        "profit_take": Param(3.0, 0.1, 3.0, tunable=False, description="Not used (exit at the open)"),
        "stop_loss": Param(1.0, 0.2, 1.0, tunable=False, description="Not used (exit at the open)"),
    }

    def option_window(self):
        return (0, 50)

    def maybe_enter(self, data) -> bool:
        if self.p.skip_weekends and (next_tday(self.today) - self.today).days > 1:
            return False
        c = list(self.hist[self.underlyings()[0]].c)
        if self.p.trend_ma:
            ma = sma(c, self.p.trend_ma)
            if ma is None or c[-1] < ma:
                return False
        pct = self.reg.get("iv_pct")
        if self.p.max_iv_pct < 1.0 and (pct is None or pct > self.p.max_iv_pct):
            return False
        return self.buy_directional(1, target_dte=self.p.target_dte, delta=self.p.long_delta,
                                    structure=self.p.structure, width_pct=self.p.width_pct, lo=1) is not None

    def on_open(self, data) -> None:
        for pos in list(self.book):
            self.close_position(pos, "open")

    def should_exit(self, pos: Position) -> str | None:
        return "missed_open" if pos.entry_date < self.today else None


# ============================================================================ 4. calendar / diagonal

class CalendarSpread(SystematicBase):
    NAME = "calendar_spread"
    STYLE = "term structure, debit"
    DESCRIPTION = ("Sell a near-dated option and buy a later one (same strike: calendar; long leg deeper "
                   "in the money: diagonal) when the front of the vol curve is rich versus the back. Sold "
                   "as a unit before the short leg expires.")
    FEASIBILITY = ("Feasible on daily data. Risk is the debit. In the VIX-model chain the curve between 9 "
                   "and 30 days is real (VIX9D vs VIX) but flat beyond 30 days, so back-month moves are "
                   "understated; check on real chains (DoltHub SPY) before trusting the size of the edge.")
    PARAMS = {
        **LONG,
        "max_positions": Param(2, 1, 5, kind="int", step=1, description="Concurrent open positions"),
        "structure": Param("calendar", kind="choice", choices=["calendar", "diagonal"],
                           description="Same strike, or back leg at long_delta / front leg at short_delta"),
        "option_type": Param("call", kind="choice", choices=["call", "put", "trend"],
                             description="Calls, puts, or calls above the 50-day MA and puts below"),
        "front_dte": Param(10, 3, 30, kind="int", step=1, description="Days to expiry of the sold leg"),
        "back_dte": Param(45, 20, 120, kind="int", step=1, description="Days to expiry of the bought leg"),
        "long_delta": Param(0.60, 0.40, 0.85, description="Diagonal: delta of the bought back-month leg"),
        "short_delta": Param(0.35, 0.15, 0.50, description="Diagonal: delta of the sold front leg"),
        "min_term_ratio": Param(0.90, 0.70, 1.20, description="Enter only if front IV / back IV is at least this"),
        "max_iv_pct": Param(1.0, 0.1, 1.0, description="Skip when 30-day IV is above this 1-year percentile"),
        "exit_dte": Param(1, 0, 7, kind="int", step=1, description="Sell when the short leg is this close to expiry"),
        "entry_every_days": Param(5, 1, 30, kind="int", step=1, description="Minimum days between entries"),
        "profit_take": Param(0.30, 0.10, 1.50, description="Sell at this profit as a fraction of the debit"),
        "stop_loss": Param(0.50, 0.20, 1.0, description="Sell after losing this fraction of the debit"),
    }

    def option_window(self):
        return (0, 130)

    def maybe_enter(self, data) -> bool:
        r = self.reg
        if not r.get("term") or r["term"] < self.p.min_term_ratio:
            return False
        if self.p.max_iv_pct < 1.0 and (r.get("iv_pct") is None or r["iv_pct"] > self.p.max_iv_pct):
            return False
        ch, spot = self.chain(), self.spot()
        if ch is None or not spot:
            return False
        front = self.pick_expiry(ch, self.p.front_dte, lo=self.p.exit_dte + 2)
        back = self.pick_expiry(ch, self.p.back_dte, lo=(front - self.today).days + 14 if front else None)
        if front is None or back is None or back <= front:
            return False
        call = self.p.option_type == "call"
        if self.p.option_type == "trend":
            ma = sma(self.hist[self.underlyings()[0]].c, 50)
            call = ma is None or spot >= ma
        sgn = 1 if call else -1
        if self.p.structure == "calendar":
            short = self.by_strike(ch, front, spot, call)
            long = self.by_strike(ch, back, C.c_strike(short), call) if short is not None else None
            if long is not None and C.c_strike(long) != C.c_strike(short):
                return False
        else:
            long = self.pick_delta(ch, back, sgn * self.p.long_delta, spot)
            short = self.pick_delta(ch, front, sgn * self.p.short_delta, spot)
        if short is None or long is None:
            return False
        debit = (C.c_ask(long) - C.c_bid(short)) * C.MULTIPLIER
        if debit <= 0:
            return False
        return self.open_position(self.NAME, [(long, 1), (short, -1)], self.contracts_for(debit),
                                  max_loss_per_unit=debit, meta={"term": r["term"], "call": call}) is not None


# ============================================================================ 5. 0DTE dealer gamma

class DealerGamma(SystematicBase):
    NAME = "dealer_gamma"
    STYLE = "0DTE, dealer positioning"
    TRADE_AT_OPEN = True
    DESCRIPTION = ("Trade the open-to-close move with same-day (0DTE) options according to the estimated "
                   "dealer gamma: when dealers are short gamma their hedging pushes moves further, so "
                   "follow the opening gap; when long gamma they dampen moves, so fade it. Sold by the close.")
    FEASIBILITY = ("Real dealer gamma needs open interest by strike (Schwab chains have it; the VIX-model "
                   "and DoltHub backtest chains do not). Without it a PROXY is used: positive gamma when "
                   "the index is above its moving average with IV in the lower half of its 1-year range, "
                   "negative when below it with IV in the upper half (GUESS, unverified). Daily bars have no "
                   "intraday path, so stops and targets are only checked at the close.")
    PARAMS = {
        **LONG,
        "risk_per_trade": Param(0.05, 0.01, 0.20, log_scale=True, description="Fraction of equity paid per trade (0DTE can go to zero)"),
        "min_one_max_pct": Param(0.10, 0.0, 0.6, tunable=False, description="Take 1 contract if its debit is at most this fraction of equity"),
        "mode": Param("auto", kind="choice", choices=["auto", "follow", "fade"],
                      description="auto: follow gaps in negative gamma, fade them in positive gamma"),
        "min_gap": Param(0.003, 0.0, 0.02, description="Trade only opening gaps at least this large (fraction)"),
        "ma_days": Param(20, 5, 100, kind="int", step=5, description="Proxy: moving average for the gamma regime"),
        "long_delta": Param(0.40, 0.15, 0.60, description="Delta of the bought 0DTE option"),
        "max_dte": Param(0, 0, 3, kind="int", step=1, description="Use the nearest expiry within this many days (0 = same day only)"),
        "entry_every_days": Param(1, 1, 1, kind="int", tunable=False, description="Every day"),
        "exit_dte": Param(0, 0, 0, kind="int", tunable=False, description="Sold at the close"),
        "profit_take": Param(3.0, 0.5, 3.0, tunable=False, description="Not used intraday (daily bars)"),
        "stop_loss": Param(1.0, 0.2, 1.0, tunable=False, description="Not used intraday (daily bars)"),
    }

    def option_window(self):
        return (0, 40)

    def gamma_sign(self, data) -> int:
        """+1 dealers long gamma, -1 short gamma, 0 unknown."""
        sym = self.underlyings()[0]
        chain = C.get_chain(data, sym)
        spot = self.sym_spot(sym)
        if chain is not None and spot:
            gex, oi = 0.0, 0.0
            for q in C.chain_contracts(chain):
                n = float(getattr(q, "open_interest", 0) or 0)
                if n <= 0:
                    continue
                oi += n
                g = S.contract_greeks(q, spot, self.today)["gamma"]
                # naive dealer book: customers buy calls (dealers short) are offset by covered-call
                # supply; the common public convention is dealers long calls, short puts
                gex += (1 if C.c_is_call(q) else -1) * g * n * C.MULTIPLIER * spot * spot * 0.01
            if oi > 0:
                return 1 if gex > 0 else -1
        c = list(self.hist[sym].c)
        ma = sma(c, self.p.ma_days)
        pct = self.reg.get("iv_pct")
        if ma is None or pct is None:
            return 0
        if c[-1] > ma and pct < 0.5:
            return 1
        if c[-1] < ma and pct > 0.5:
            return -1
        return 0

    def on_open(self, data) -> None:
        sym = self.underlyings()[0]
        h = self.hist[sym]
        if len(self.book) >= self.p.max_positions or len(h) < self.p.ma_days + 1:
            return
        bar = C.get_bar(data, sym)
        o = getattr(bar, "open", None) or C.bar_close(data, sym)
        gap = o / h.c[-1] - 1.0
        if abs(gap) < self.p.min_gap or gap == 0:
            return
        g = self.gamma_sign(data)
        follow = {"follow": True, "fade": False}.get(self.p.mode)
        if follow is None:
            if g == 0:
                return
            follow = g < 0
        d = (1 if gap > 0 else -1) * (1 if follow else -1)
        if self.buy_directional(d, target_dte=0, delta=self.p.long_delta, hi=self.p.max_dte,
                                meta={"gap": gap, "gamma": g}) is not None:
            self.last_entry = self.today

    def maybe_enter(self, data) -> bool:
        return False   # entries happen at the open

    def should_exit(self, pos: Position) -> str | None:
        return "eod"   # never hold a 0DTE trade overnight


# ============================================================================ 6. tail hedge

class TailHedge(SystematicBase):
    NAME = "tail_hedge"
    STYLE = "tail hedge, long vol"
    DESCRIPTION = ("Buy cheap far out-of-the-money puts when implied vol is low in its 1-year range, roll "
                   "them before the last month, and sell into a volatility spike. Meant as a portfolio "
                   "sleeve: on its own it usually loses small amounts and wins rarely and big.")
    FEASIBILITY = ("Feasible on daily data. The VIX-model chain's skew is a fitted straight line, so far "
                   "OTM put prices (and their crash-day gains) are approximate.")
    PARAMS = {
        **LONG,
        "risk_per_trade": Param(0.02, 0.005, 0.10, log_scale=True, description="Fraction of equity spent per hedge"),
        "min_one_max_pct": Param(0.10, 0.0, 0.6, tunable=False, description="Take 1 contract if it costs at most this fraction of equity"),
        "put_delta": Param(0.10, 0.03, 0.25, description="Absolute delta of the bought put"),
        "target_dte": Param(90, 30, 180, kind="int", step=5, description="Target days to expiry"),
        "exit_dte": Param(30, 7, 60, kind="int", step=1, description="Roll (sell) at this many days to expiry"),
        "max_iv_pct": Param(0.30, 0.05, 1.0, description="Buy only when 30-day IV is at or below this 1-year percentile"),
        "spike_pct": Param(0.90, 0.5, 1.0, description="Sell a profitable hedge when IV reaches this percentile"),
        "entry_every_days": Param(21, 5, 63, kind="int", step=1, description="Minimum days between purchases"),
        "profit_take": Param(3.0, 0.5, 10.0, description="Sell at this profit as a multiple of the debit"),
        "stop_loss": Param(1.0, 0.5, 1.0, tunable=False, description="Hedges are held to the roll date"),
    }

    def option_window(self):
        return (0, 200)

    def maybe_enter(self, data) -> bool:
        pct = self.reg.get("iv_pct")
        if pct is None or pct > self.p.max_iv_pct:
            return False
        return self.buy_directional(-1, target_dte=self.p.target_dte, delta=self.p.put_delta,
                                    lo=self.p.exit_dte + 20) is not None

    def should_exit(self, pos: Position) -> str | None:
        pct = self.reg.get("iv_pct")
        if pct is not None and pct >= self.p.spike_pct and pos.pnl > 0:
            return "vol_spike"
        return None


# ============================================================================ 7. VIX regime switching

class VixRegime(SystematicBase):
    NAME = "vix_regime"
    STYLE = "regime switching"
    DESCRIPTION = ("Own calls while the volatility curve is in contango (9-day IV below 30-day) and IV is "
                   "not extreme; halve the size in the caution band; when the curve inverts, go flat or "
                   "buy puts. Exits when the regime changes.")
    FEASIBILITY = ("Feasible on daily data; the regime comes from the chain's own implied vols, so it works "
                   "the same on DoltHub or Schwab chains. Inversion is a lagging risk-off signal.")
    PARAMS = {
        **LONG,
        "contango_max": Param(0.92, 0.70, 1.00, description="Full size when front/back IV is below this"),
        "invert_min": Param(1.00, 0.90, 1.20, description="Risk-off when front/back IV is above this"),
        "max_iv_pct": Param(0.85, 0.3, 1.0, description="No new calls above this 1-year IV percentile"),
        "risk_off": Param("flat", kind="choice", choices=["flat", "put"], description="What to hold when inverted"),
        "structure": STRUCTURE,
        "long_delta": Param(0.55, 0.30, 0.85, description="Delta of the bought option"),
        "width_pct": Param(0.04, 0.01, 0.10, description="Debit spread width as a fraction of spot"),
        "target_dte": Param(45, 14, 120, kind="int", step=1, description="Target days to expiry"),
        "exit_dte": Param(14, 3, 45, kind="int", step=1, description="Sell when this close to expiry"),
        "entry_every_days": Param(5, 1, 30, kind="int", step=1, description="Minimum days between entries"),
        "profit_take": Param(1.0, 0.2, 3.0, description="Sell at this profit as a fraction of the debit"),
        "stop_loss": Param(0.5, 0.2, 1.0, description="Sell after losing this fraction of the debit"),
    }

    def option_window(self):
        return (0, 130)

    def state(self) -> int:
        """+2 risk-on, +1 caution, -1 risk-off, 0 unknown."""
        t, pct = self.reg.get("term"), self.reg.get("iv_pct")
        if t is None:
            return 0
        if t >= self.p.invert_min:
            return -1
        if pct is not None and pct > self.p.max_iv_pct:
            return 0
        return 2 if t < self.p.contango_max else 1

    def maybe_enter(self, data) -> bool:
        s = self.state()
        if s > 0:
            d, mult = 1, (1.0 if s == 2 else 0.5)
        elif s < 0 and self.p.risk_off == "put":
            d, mult = -1, 1.0
        else:
            return False
        if any(p.meta.get("dir") == d for p in self.book):
            return False
        return self.buy_directional(d, target_dte=self.p.target_dte, delta=self.p.long_delta,
                                    structure=self.p.structure, width_pct=self.p.width_pct,
                                    lo=self.p.exit_dte + 10, size_mult=mult, meta={"state": s}) is not None

    def should_exit(self, pos: Position) -> str | None:
        s = self.state()
        d = pos.meta.get("dir", 0)
        if d > 0 and s < 0 or d < 0 and s > 0:
            return "regime_change"
        return None


# ============================================================================ 8. seasonality

FOMC_EXTRA = {   # statement days before the signal calendar's 2019 start (federalreserve.gov)
    2017: ["02-01", "03-15", "05-03", "06-14", "07-26", "09-20", "11-01", "12-13"],
    2018: ["01-31", "03-21", "05-02", "06-13", "08-01", "09-26", "11-08", "12-19"],
}


def fomc_days() -> set[dt.date]:
    from ...signals.calendar import FOMC_SCHEDULED
    out = set()
    for y, days in {**FOMC_EXTRA, **FOMC_SCHEDULED}.items():
        out |= {dt.date.fromisoformat(f"{y}-{md}") for md in days}
    return out


class Seasonality(SystematicBase):
    NAME = "seasonality"
    STYLE = "calendar anomaly"
    TRADE_AT_OPEN = True
    DESCRIPTION = ("Buy calls into historically strong calendar windows: the turn of the month (last "
                   "`tom_before` trading days to the `tom_after`-th of the next month), monthly option-"
                   "expiration week, and the day before an FOMC statement (sold at the FOMC-day open or close).")
    FEASIBILITY = ("Fully feasible on daily data; dates are rule-based (NYSE holidays, third Fridays) and FOMC "
                   "days are hard-coded from 2017. The effects are a few tenths of a percent, so option "
                   "costs decide whether any survive.")
    PARAMS = {
        **LONG,
        "max_positions": Param(2, 1, 3, kind="int", step=1, description="Concurrent open positions (windows can overlap)"),
        "windows": Param("all", kind="choice", choices=["all", "month_end", "opex", "pre_fomc"],
                         description="Which calendar windows to trade"),
        "tom_before": Param(1, 1, 5, kind="int", step=1, description="Turn of month: enter this many trading days before month end"),
        "tom_after": Param(3, 1, 5, kind="int", step=1, description="Turn of month: exit at the close of this trading day of the new month"),
        "fomc_exit": Param("open", kind="choice", choices=["open", "close"], description="Sell the pre-FOMC trade at the FOMC-day open or close"),
        "trend_ma": Param(0, 0, 250, kind="int", step=10, description="Only trade above this MA (0 = off)"),
        "structure": STRUCTURE,
        "long_delta": Param(0.55, 0.30, 0.85, description="Delta of the bought call"),
        "width_pct": Param(0.015, 0.005, 0.05, description="Debit spread width as a fraction of spot"),
        "target_dte": Param(14, 5, 45, kind="int", step=1, description="Target days to expiry"),
        "exit_dte": Param(1, 0, 5, kind="int", step=1, description="Safety exit this close to expiry"),
        "entry_every_days": Param(0, 0, 0, kind="int", tunable=False, description="Windows decide entries"),
        "profit_take": Param(3.0, 0.2, 3.0, description="Sell early at this profit as a fraction of the debit"),
        "stop_loss": Param(1.0, 0.2, 1.0, description="Sell after losing this fraction of the debit"),
    }

    def option_window(self):
        return (0, 50)

    def setup(self) -> None:
        super().setup()
        self.fomc = fomc_days()

    # ---- calendar helpers
    @staticmethod
    def _tdays_left_in_month(d: dt.date) -> int:
        n, x = 0, next_tday(d)
        while x.month == d.month:
            n, x = n + 1, next_tday(x)
        return n

    @staticmethod
    def _tday_of_month(d: dt.date) -> int:
        from ...signals.calendar import is_trading_day
        return sum(1 for i in range(1, d.day + 1) if is_trading_day(d.replace(day=i)))

    def _active_windows(self) -> list[tuple[str, dt.date, str]]:
        """Windows to enter today: (name, exit date, exit session)."""
        from ...signals.calendar import monthly_opex
        d, out, w = self.today, [], self.p.windows
        if w in ("all", "month_end") and self._tdays_left_in_month(d) == self.p.tom_before - 1:
            x = next_tday(d)
            while self._tday_of_month(x) < self.p.tom_after:
                x = next_tday(x)
            out.append(("month_end", x, "close"))
        if w in ("all", "opex"):
            nxt = next_tday(d)
            opex = monthly_opex(nxt.year, nxt.month)
            # last trading day before the Monday of expiration week
            monday = opex - dt.timedelta(days=opex.weekday())
            if d == prev_tday(monday) and d < opex:
                out.append(("opex", opex, "close"))
        if w in ("all", "pre_fomc"):
            nxt = next_tday(d)
            if nxt in self.fomc:
                out.append(("pre_fomc", nxt, self.p.fomc_exit))
        return out

    def maybe_enter(self, data) -> bool:
        if self.p.trend_ma:
            ma = sma(self.hist[self.underlyings()[0]].c, self.p.trend_ma)
            if ma is None or self.hist[self.underlyings()[0]].c[-1] < ma:
                return False
        opened = False
        for name, exit_day, session in self._active_windows():
            if len(self.book) >= self.p.max_positions or any(p.meta.get("window") == name for p in self.book):
                continue
            hold = (exit_day - self.today).days
            pos = self.buy_directional(1, target_dte=max(self.p.target_dte, hold + self.p.exit_dte + 3),
                                       delta=self.p.long_delta, structure=self.p.structure,
                                       width_pct=self.p.width_pct, lo=hold + self.p.exit_dte + 2,
                                       meta={"window": name, "exit": exit_day, "session": session},
                                       tag=f"{self.NAME}:{name}")
            opened = opened or pos is not None
        return opened

    def on_open(self, data) -> None:
        for pos in list(self.book):
            if pos.meta.get("session") == "open" and self.today >= pos.meta["exit"]:
                self.close_position(pos, "window_end")

    def should_exit(self, pos: Position) -> str | None:
        return "window_end" if self.today >= pos.meta.get("exit", self.today + dt.timedelta(days=1)) else None


# ============================================================================ 9. SPY vs QQQ stat arb

class SpyQqqStatArb(SystematicBase):
    NAME = "spy_qqq_stat_arb"
    STYLE = "relative value, pairs"
    DESCRIPTION = ("Pairs trade on QQQ versus SPY: when the beta-hedged log spread is stretched by more than "
                   "`entry_z` standard deviations, buy the cheap side's calls and the rich side's puts, sized "
                   "to offset each other's market exposure; sell both when the spread reverts.")
    FEASIBILITY = ("Feasible on daily data. Long options on both legs pay two spreads and two thetas, and "
                   "the QQQ chain is modelled from VXN without real QQQ quotes to check it, so treat QQQ "
                   "prices as approximate. SPY and QQQ are ~0.9 correlated, so stretches are small and slow.")
    PARAMS = {
        **LONG,
        "symbol": Param("SPY,QQQ", kind="choice", choices=["SPY,QQQ"], tunable=False, description="The pair: SPY and QQQ"),
        "risk_per_trade": Param(0.15, 0.02, 0.40, log_scale=True, description="Fraction of equity paid for both legs together"),
        "min_one_max_pct": Param(0.45, 0.0, 0.6, tunable=False, description="Take one unit of the pair if it costs at most this fraction of equity"),
        "lookback": Param(60, 20, 250, kind="int", step=5, description="Days for the hedge ratio and the z-score"),
        "entry_z": Param(2.0, 1.0, 3.5, description="Open when |z| reaches this"),
        "exit_z": Param(0.5, 0.0, 1.5, description="Close when |z| falls to this"),
        "max_hold_days": Param(30, 5, 60, kind="int", step=1, description="Close after this many calendar days"),
        "structure": STRUCTURE,
        "long_delta": Param(0.50, 0.30, 0.80, description="Delta of each bought option"),
        "width_pct": Param(0.03, 0.01, 0.08, description="Debit spread width as a fraction of spot"),
        "target_dte": Param(45, 14, 90, kind="int", step=1, description="Target days to expiry"),
        "exit_dte": Param(10, 2, 30, kind="int", step=1, description="Sell when this close to expiry"),
        "entry_every_days": Param(1, 1, 10, kind="int", step=1, description="Minimum days between entries"),
        "profit_take": Param(0.5, 0.1, 2.0, description="Close the pair at this combined profit (fraction of debit)"),
        "stop_loss": Param(0.5, 0.2, 1.0, description="Close the pair after losing this fraction of the debit"),
    }

    def option_window(self):
        return (0, 100)

    def signal_update(self, data) -> None:
        self.z, self.beta = self.spread_z()

    def spread_z(self) -> tuple[float | None, float | None]:
        n = int(self.p.lookback)
        s, q = (list(self.hist[x].c) for x in ("SPY", "QQQ"))
        if len(s) < n + 1 or len(q) < n + 1:
            return None, None
        s, q = s[-(n + 1):], q[-(n + 1):]
        rs, rq = S._logret(s), S._logret(q)
        ms, mq = S._mean(rs), S._mean(rq)
        var = sum((a - ms) ** 2 for a in rs)
        beta = sum((a - ms) * (b - mq) for a, b in zip(rs, rq)) / var if var > 0 else 1.0
        spread = [math.log(b) - beta * math.log(a) for a, b in zip(s, q)]
        sd = math.sqrt(S._var(spread[:-1])) or 1e-9
        return (spread[-1] - S._mean(spread[:-1])) / sd, beta

    def maybe_enter(self, data) -> bool:
        z, beta = getattr(self, "z", None), getattr(self, "beta", None)
        if z is None or abs(z) < self.p.entry_z or self.book:
            return False
        rich, cheap = ("QQQ", "SPY") if z > 0 else ("SPY", "QQQ")
        legs = {}
        for sym, d in ((cheap, 1), (rich, -1)):
            ch = C.get_chain(self.data, sym)
            exp = self.pick_expiry(ch, self.p.target_dte, lo=self.p.exit_dte + 10) if ch is not None else None
            if exp is None:
                return False
            lg, debit = self.directional_legs(sym, d, exp, self.p.long_delta, self.p.structure, self.p.width_pct)
            if not lg:
                return False
            legs[sym] = (lg, debit)
        # dollar-delta hedge: QQQ moves ~beta x SPY, so one QQQ unit pairs with ~beta x Sq/Ss SPY units
        ss, sq = self.sym_spot("SPY"), self.sym_spot("QQQ")
        ratio = max(1, round((beta or 1.0) * sq / ss)) if ss and sq else 1
        per_unit = legs["QQQ"][1] + ratio * legs["SPY"][1]
        units = self.contracts_for(per_unit)
        if units <= 0:
            return False
        pid = next(_pair_ids)
        tag = f"{self.NAME}#{pid}"
        opened = []
        for sym, n in (("QQQ", units), ("SPY", units * ratio)):
            lg, debit = legs[sym]
            pos = self.open_position(tag, lg, n, max_loss_per_unit=debit, underlying=sym,
                                     meta={"pair": pid, "z": z, "dir": 1 if sym == cheap else -1})
            if pos is None:
                for p in opened:
                    self.close_position(p, "leg_failed")
                return False
            opened.append(pos)
        return True

    def _manage_exits(self, data) -> None:
        pairs: dict[int, list[Position]] = {}
        for pos in self.book:
            pairs.setdefault(pos.meta.get("pair", pos.id), []).append(pos)
        z = getattr(self, "z", None)
        for legs in pairs.values():
            basis = sum(abs(p.premium) for p in legs)
            pnl = sum(p.pnl for p in legs)
            dte = min((p.min_expiry - self.today).days for p in legs)
            age = (self.today - legs[0].entry_date).days
            entry_z = legs[0].meta.get("z", 0.0)
            reason = None
            if len(legs) < 2:
                reason = "broken_pair"
            elif z is not None and (abs(z) <= self.p.exit_z or z * entry_z < 0):
                reason = "reverted"
            elif age >= self.p.max_hold_days:
                reason = "max_hold"
            elif dte <= self.p.exit_dte:
                reason = "dte"
            elif basis > 0 and pnl >= self.p.profit_take * basis:
                reason = "profit"
            elif basis > 0 and pnl <= -self.p.stop_loss * basis:
                reason = "stop"
            if reason:
                for p in legs:
                    self.close_position(p, reason)
