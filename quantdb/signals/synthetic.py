"""Synthetic market with *planted* event and news effects, to prove the pipeline can find a real
signal and reject a fake one. Not evidence about real markets.

Planted: macro release days (CPI, jobs, FOMC) get extra variance; market news turns negative and
busier a few days before stress regimes (a noisy leading signal); a placebo news stream is noise.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd

from ..optimize.synthetic import synthetic_market
from .calendar import market_calendar
from .news import NewsItem, news_signals
from .regime import series_signals
from .store import SignalStore

EVENT_VOL = {"event.cpi": 0.012, "event.jobs": 0.008, "event.fomc": 0.010}  # extra daily sd on the day


def synthetic_event_world(start="2015-01-01", end="2024-12-31", seed: int = 11, news_lead_days: int = 3,
                          news_noise: float = 0.6):
    mkt = synthetic_market(start, end, seed=seed)
    rng = np.random.default_rng(seed + 1)
    idx = mkt.index
    cal = market_calendar(idx[0].date(), idx[-1].date())
    extra = np.zeros(len(idx))
    pos = {d: i for i, d in enumerate(idx)}
    for s in cal:
        sd = EVENT_VOL.get(s.name)
        i = pos.get(pd.Timestamp(s.event_time.date()))
        if sd and i is not None:
            extra[i] += rng.normal(0, sd)
    r = mkt["ret"].values + extra
    mkt["ret"] = r
    mkt["close"] = mkt["close"].iloc[0] * np.exp(np.cumsum(r) - r[0])
    rv = pd.Series(r, idx).rolling(21, min_periods=5).std().bfill() * np.sqrt(252)
    # implied vol: level from the base model, plus a pre-event bump in the 9-day tenor
    vix = mkt["iv"] * 100
    days_to_macro = pd.Series(99, index=idx)
    for s in cal:
        if s.name in EVENT_VOL:
            d = pd.Timestamp(s.event_time.date())
            near = (idx <= d) & (idx > d - pd.Timedelta(days=9))
            days_to_macro[near] = np.minimum(days_to_macro[near], (d - idx[near]).days)
    vix9d = vix * (1 + 0.08 * (days_to_macro < 7)) + rng.normal(0, 0.3, len(idx))
    vix3m = vix.ewm(span=63).mean() * 1.05 + 1.0

    store = SignalStore(cal)
    store.add_many(series_signals("regime.vix", vix))
    store.add_many(series_signals("regime.vix3m", vix3m))
    store.add_many(series_signals("regime.vix9d", vix9d))

    # news: stress leads with noise
    stress_ahead = mkt["stress"].astype(float).shift(-news_lead_days).fillna(0).values
    items, placebo = [], []
    for i, d in enumerate(idx):
        n = int(rng.poisson(6 + 10 * stress_ahead[i]))
        for _ in range(n):
            mood = -0.6 * stress_ahead[i] + 0.15 + rng.normal(0, news_noise)
            word = "plunge fears war selloff" if mood < -0.3 else "rally record gains" if mood > 0.3 else "update"
            ts = datetime.combine(d.date(), time(int(rng.integers(6, 20)), int(rng.integers(0, 60))))
            items.append(NewsItem(ts, f"Markets {word}", source="synthetic"))
        for _ in range(int(rng.poisson(8))):
            ts = datetime.combine(d.date(), time(int(rng.integers(6, 20)), int(rng.integers(0, 60))))
            word = "plunge fears" if rng.random() < 0.4 else "rally record"
            placebo.append(NewsItem(ts, f"Markets {word}", source="placebo"))
    store.add_many(news_signals(items))
    placebo_store = SignalStore(news_signals(placebo))
    return mkt, store, placebo_store
