"""Scheduled market events: FOMC, CPI, jobs report, OPEX / quad witching, VIX expiry, earnings.

Scheduled events are the one signal type that is legitimately known *before* it happens, so each
row's ``available_at`` is when the date was published, not when the event occurs. Event times are
US/Eastern: FOMC statements 14:00, CPI and jobs reports 08:30, OPEX at the 16:00 close.

Exact vs approximate
- FOMC: hard-coded statement days. 2021-2027 checked against federalreserve.gov/monetarypolicy/
  fomccalendars.htm on 2026-12-14; 2019-2020 (incl. the two unscheduled March 2020 cuts) are from
  memory (GUESS, verify). 2028+ must be added when published.
- OPEX, quad witching, VIX expiry: exact by rule, with NYSE holidays.
- CPI and jobs report: *rule-based approximations* (payload ``approx=True``). Spot check: jobs
  rule matched all of Jul-Dec 2023; CPI rule matched 4 of 6 dates in H1 2024 (off by one day on
  the others). BLS dates drift and
  shutdowns move them (Oct-Nov 2025). For exact dates load them with
  ``sources.fred_release_dates`` (free FRED key) or ``load_event_csv``. Approximate dates are fine
  for "is there a CPI release in my holding window" over 2+ weeks, not for day-of trades.
- Earnings: from your CSV or SEC EDGAR 8-K Item 2.02 filings (``sources.edgar_earnings``).
"""
from __future__ import annotations

import csv
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from .store import MARKET, Signal, as_datetime

# --------------------------------------------------------------------------- NYSE holidays

def _easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(y, month, day)


def _nth_weekday(y: int, m: int, weekday: int, n: int) -> date:
    d = date(y, m, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_weekday(y: int, m: int, weekday: int) -> date:
    d = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: date) -> date | None:
    if d.weekday() == 5:  # Saturday -> Friday, except New Year's Day (NYSE rule)
        return None if (d.month, d.day) == (1, 1) else d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


SPECIAL_CLOSURES = {date(2018, 12, 5), date(2025, 1, 9)}  # national days of mourning


@lru_cache(maxsize=None)
def nyse_holidays(y: int) -> frozenset[date]:
    hs = [_observed(date(y, 1, 1)), _nth_weekday(y, 1, 0, 3), _nth_weekday(y, 2, 0, 3),
          _easter(y) - timedelta(days=2), _last_weekday(y, 5, 0),
          _observed(date(y, 6, 19)) if y >= 2022 else None, _observed(date(y, 7, 4)),
          _nth_weekday(y, 9, 0, 1), _nth_weekday(y, 11, 3, 4), _observed(date(y, 12, 25))]
    return frozenset([h for h in hs if h] + [d for d in SPECIAL_CLOSURES if d.year == y])


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


def prev_trading_day(d: date) -> date:
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def next_trading_day(d: date) -> date:
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def _months(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def _ev(name, d: date, t: time, known: datetime, source: str, entity: str = MARKET, **payload) -> Signal:
    return Signal(name, entity, datetime.combine(d, t), known, 1.0, source, payload)


# --------------------------------------------------------------------------- FOMC

# Second day of each scheduled meeting (statement 14:00 ET). SEP = Summary of Economic Projections.
FOMC_SCHEDULED = {
    2019: ["01-30", "03-20", "05-01", "06-19", "07-31", "09-18", "10-30", "12-11"],
    2020: ["01-29", "04-29", "06-10", "07-29", "09-16", "11-05", "12-16"],  # March meeting replaced by 3/15
    2021: ["01-27", "03-17", "04-28", "06-16", "07-28", "09-22", "11-03", "12-15"],
    2022: ["01-26", "03-16", "05-04", "06-15", "07-27", "09-21", "11-02", "12-14"],
    2023: ["02-01", "03-22", "05-03", "06-14", "07-26", "09-20", "11-01", "12-13"],
    2024: ["01-31", "03-20", "05-01", "06-12", "07-31", "09-18", "11-07", "12-18"],
    2025: ["01-29", "03-19", "05-07", "06-18", "07-30", "09-17", "10-29", "12-10"],
    2026: ["01-28", "03-18", "04-29", "06-17", "07-29", "09-16", "10-28", "12-09"],
    # 2027 is tentative per the Fed. Oct 26-27 2027 is a strategy-only meeting (no policy decision)
    # and there is no December meeting; the Fed moved this calendar on 2026-11-12.
    2027: ["01-27", "03-17", "04-28", "06-09", "07-28", "09-15", "11-17"],
}
FOMC_SEP = {"2027-11-17"}  # SEP meetings outside the usual Mar/Jun/Sep/Dec
# Unscheduled moves: known only when announced.
FOMC_UNSCHEDULED = [datetime(2020, 3, 3, 10, 0), datetime(2020, 3, 15, 17, 0)]


def fomc_events(start: date | None = None, end: date | None = None) -> list[Signal]:
    out = []
    for y, days in FOMC_SCHEDULED.items():
        known = datetime(y - 1, 8, 1)  # GUESS: next year's calendar is published by mid-year
        for md in days:
            d = date.fromisoformat(f"{y}-{md}")
            out.append(_ev("event.fomc", d, time(14, 0), known, "fed-calendar",
                           sep=d.month in (3, 6, 9, 12) or d.isoformat() in FOMC_SEP, scheduled=True))
    for t in FOMC_UNSCHEDULED:
        out.append(Signal("event.fomc", MARKET, t, t, 1.0, "fed-calendar", {"sep": False, "scheduled": False}))
    return [s for s in out if (start is None or s.event_time.date() >= start) and (end is None or s.event_time.date() <= end)]


# --------------------------------------------------------------------------- option expirations

def monthly_opex(y: int, m: int) -> date:
    """Standard monthly expiration: third Friday, moved to Thursday when it is a holiday."""
    return prev_trading_day(_nth_weekday(y, m, 4, 3))


def vix_expiry(y: int, m: int) -> date:
    """VIX futures/options settle on the Wednesday 30 days before the next month's SPX expiry."""
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    d = _nth_weekday(ny, nm, 4, 3) - timedelta(days=30)
    return d if is_trading_day(d) else prev_trading_day(d)


def opex_events(start: date, end: date) -> list[Signal]:
    out = []
    for y, m in _months(start, end):
        d = monthly_opex(y, m)
        known = datetime(y - 1, 1, 1)
        out.append(_ev("event.opex", d, time(16, 0), known, "rule", quad=m in (3, 6, 9, 12)))
        v = vix_expiry(y, m)
        out.append(_ev("event.vix_expiry", v, time(9, 30), known, "rule"))
    return [s for s in out if start <= s.event_time.date() <= end]


# --------------------------------------------------------------------------- macro releases (approx)

def jobs_report_events(start: date, end: date) -> list[Signal]:
    """Employment Situation (NFP), 08:30 ET. Rule: the third Friday after the week containing the
    12th of the reference month; holiday Fridays move to the prior business day. APPROXIMATE."""
    out = []
    for y, m in _months(start - timedelta(days=45), end):
        d12 = date(y, m, 12)
        sat = d12 + timedelta(days=(5 - d12.weekday()) % 7)
        rel = sat + timedelta(days=6 + 14)  # third Friday after that Saturday
        # holiday Friday: New Year's Day pushes a week later (Jan 8 2021), July 4 a day earlier
        rel = rel + timedelta(days=7) if (rel.month, rel.day) == (1, 1) else prev_trading_day(rel)
        out.append(_ev("event.jobs", rel, time(8, 30), datetime.combine(rel, time()) - timedelta(days=180),
                       "rule-approx", approx=True, ref_month=f"{y}-{m:02d}"))
    return [s for s in out if start <= s.event_time.date() <= end]


def cpi_events(start: date, end: date) -> list[Signal]:
    """CPI, 08:30 ET. APPROXIMATION: the Tue/Wed/Thu closest to the 12th of the following month.
    Load exact dates (FRED release 10) for anything that depends on the day."""
    out = []
    for y, m in _months(start - timedelta(days=45), end):
        ry, rm = (y + 1, 1) if m == 12 else (y, m + 1)
        target = date(ry, rm, 12)
        cands = [target + timedelta(days=k) for k in range(-4, 5)]
        cands = [c for c in cands if c.weekday() in (1, 2, 3) and is_trading_day(c)]
        rel = min(cands, key=lambda c: abs((c - target).days))
        out.append(_ev("event.cpi", rel, time(8, 30), datetime.combine(rel, time()) - timedelta(days=180),
                       "rule-approx", approx=True, ref_month=f"{y}-{m:02d}"))
    return [s for s in out if start <= s.event_time.date() <= end]


# --------------------------------------------------------------------------- earnings and CSV loaders

EARNINGS_TIMES = {"bmo": time(7, 0), "amc": time(16, 5), "dmh": time(12, 0), "": time(16, 5)}


def earnings_events(rows: Iterable[dict], lead_days: int = 14, source: str = "csv") -> list[Signal]:
    """``rows``: dicts with ticker, date, optional when (bmo/amc/dmh) and announced (date the
    date itself was published). Without ``announced``, the date is assumed known ``lead_days``
    before (GUESS: most US companies confirm 2-4 weeks ahead)."""
    out = []
    for r in rows:
        d = date.fromisoformat(str(r["date"])[:10])
        when = str(r.get("when", "") or "").lower()
        t = EARNINGS_TIMES.get(when, time(16, 5))
        known = as_datetime(r["announced"]) if r.get("announced") else datetime.combine(d - timedelta(days=lead_days), time())
        out.append(Signal("event.earnings", str(r["ticker"]).upper(), datetime.combine(d, t), known, 1.0, source,
                          {"when": when or "unknown", "lead_assumed": not r.get("announced")}))
    return out


def load_event_csv(path: str | Path, name: str | None = None) -> list[Signal]:
    """Generic CSV: columns name (or pass ``name``), date, optional time (HH:MM), entity, available_at.
    Use this for exact CPI/jobs/GDP/PCE dates, Treasury auctions, elections, OPEC meetings, etc."""
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            n = name or r["name"]
            if not n.startswith("event."):
                n = "event." + n
            t = time.fromisoformat(r["time"]) if r.get("time") else time(8, 30)
            et = datetime.combine(date.fromisoformat(r["date"][:10]), t)
            known = as_datetime(r["available_at"]) if r.get("available_at") else et - timedelta(days=180)
            out.append(Signal(n, (r.get("entity") or MARKET).upper(), et, known, 1.0, "csv", {}))
    return out


def market_calendar(start: date, end: date, exact_macro: Iterable[Signal] = ()) -> list[Signal]:
    """FOMC + OPEX/VIX expiry + CPI + jobs report for a date range. Pass exact CPI/jobs dates in
    ``exact_macro`` to replace the rule-based approximations for those event names."""
    exact = list(exact_macro)
    replaced = {s.name for s in exact}
    evs = fomc_events(start, end) + opex_events(start, end) + exact
    if "event.cpi" not in replaced:
        evs += cpi_events(start, end)
    if "event.jobs" not in replaced:
        evs += jobs_report_events(start, end)
    return evs
