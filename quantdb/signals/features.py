"""Turn the point-in-time store into features, for strategies (``SignalView``) and for the
optimizer / RL allocator (``FeatureBuilder`` -> a dated DataFrame like ``rl.make_features``).

Every feature on day ``d`` uses only rows with ``available_at <= d + decision_time`` (16:00 ET by
default, the engine's bar time). Rolling transforms are applied to that point-in-time panel, so
they are backward-looking too.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from .calendar import nyse_holidays
from .news import TOPICS
from .regime import regime_features
from .store import MARKET, Signal, SignalStore

CALENDAR_EVENTS = ["event.fomc", "event.cpi", "event.jobs", "event.opex", "event.vix_expiry"]
MACRO_EVENTS = ["event.fomc", "event.cpi", "event.jobs"]
CAP = 63  # trading days; "no event within a quarter" is all the same to a 30-45 DTE book


def _holidays(y0: int, y1: int):
    import numpy as np

    return np.array(sorted(h for y in range(y0, y1 + 1) for h in nyse_holidays(y)), dtype="datetime64[D]")


def trading_days_between(a: date, b: date) -> int:
    """Signed number of NYSE trading days from a to b (0 when same day)."""
    import numpy as np

    lo, hi = min(a, b), max(a, b)
    n = int(np.busday_count(lo, hi, holidays=_holidays(lo.year, hi.year)))
    return n if b >= a else -n


@dataclass
class FeatureBuilder:
    store: SignalStore
    decision_time: time = time(16, 0)
    events: list[str] = field(default_factory=lambda: list(CALENDAR_EVENTS))
    news_halflife_days: float = 3.0
    news_z_window: int = 60

    # ------------------------------------------------------------------ public
    def build(self, dates, entity: str | None = None, groups=("calendar", "regime", "global", "news", "filings")):
        """Features for each date in ``dates`` (DatetimeIndex or iterable of dates)."""
        import pandas as pd

        idx = pd.DatetimeIndex(pd.to_datetime(list(dates))).normalize()
        times = [datetime.combine(d.date(), self.decision_time) for d in idx]
        parts = []
        if "calendar" in groups:
            parts.append(self.calendar_features(idx, times, entity))
        if "regime" in groups:
            parts.append(regime_features(self.known_panel(times, idx, ("regime.", "macro."))))
        if "global" in groups:
            g = self.known_panel(times, idx, ("global.",))
            if not g.empty:
                parts.append(self._global_transforms(g))
        if "news" in groups:
            parts.append(self.news_features(idx, times, MARKET, prefix="mkt_news"))
            if entity and entity.upper() != MARKET:
                parts.append(self.news_features(idx, times, entity, prefix="news"))
        if "filings" in groups and entity:
            parts.append(self.filing_features(idx, times, entity))
        parts = [p for p in parts if p is not None and not p.empty]
        out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=idx)
        return out.loc[:, ~out.columns.duplicated()]

    # ------------------------------------------------------------------ groups
    def calendar_features(self, idx, times, entity=None):
        import pandas as pd

        f = pd.DataFrame(index=idx)
        names = list(self.events) + (["event.earnings"] if entity else [])
        for name in names:
            ent = entity if name == "event.earnings" else MARKET
            short = name.split(".", 1)[1]
            to, since = [], []
            for t in times:
                up = self.store.upcoming(name, t, ent)
                past = self.store.past(name, t, ent)
                to.append(min(trading_days_between(t.date(), up[0].event_time.date()), CAP) if up else CAP)
                since.append(min(trading_days_between(past[-1].event_time.date(), t.date()), CAP) if past else CAP)
            f[f"{short}_days_to"] = to
            f[f"{short}_days_since"] = since
        macro = [n.split(".", 1)[1] for n in MACRO_EVENTS if n in names]
        if macro:
            f["macro_event_next_5d"] = sum((f[f"{m}_days_to"] <= 5).astype(float) for m in macro)
            f["macro_event_today_or_next"] = sum((f[f"{m}_days_to"] <= 1).astype(float) for m in macro)
        return f

    def known_panel(self, times, idx, prefixes):
        """Latest value of each series known at each decision time (columns without the prefix)."""
        import pandas as pd

        cols = {}
        for name in self.store.names():
            if not name.startswith(tuple(prefixes)):
                continue
            rows = sorted(self.store.iter_all(name), key=lambda s: s.available_at)
            rows = [s for s in rows if s.entity == MARKET and s.value is not None]
            if not rows:
                continue
            src = pd.DataFrame({"available_at": [s.available_at for s in rows], "v": [s.value for s in rows]})
            q = pd.DataFrame({"t": pd.to_datetime(times)})
            m = pd.merge_asof(q, src, left_on="t", right_on="available_at", direction="backward")
            cols[name.split(".", 1)[1]] = m["v"].values
        return pd.DataFrame(cols, index=idx)

    def _global_transforms(self, g):
        f = g.copy()
        f.columns = [f"global_{c}" for c in f.columns]
        for c in list(f.columns):
            x = f[c]
            f[f"{c}_z_63"] = (x - x.rolling(63, min_periods=20).mean()) / x.rolling(63, min_periods=20).std()
        return f

    def news_features(self, idx, times, entity, prefix="news"):
        import numpy as np
        import pandas as pd

        rows = []
        prev = None
        for t in times:
            since = prev if prev is not None else t - timedelta(days=1)
            items = self.store.as_of("news.item", t, entity, since=since)
            vals = [s.value for s in items if s.value is not None]
            r = {"n": len(items), "sent": float(np.mean(vals)) if vals else np.nan,
                 "neg_share": float(np.mean([v < -0.25 for v in vals])) if vals else np.nan}
            if entity == MARKET:
                for k in TOPICS:
                    r[f"topic_{k}"] = sum(k in s.payload.get("topics", []) for s in items)
            rows.append(r)
            prev = t
        d = pd.DataFrame(rows, index=idx)
        if d["n"].sum() == 0:
            return pd.DataFrame(index=idx)
        f = pd.DataFrame(index=idx)
        f[f"{prefix}_count"] = d["n"]
        logn = np.log1p(d["n"])
        f[f"{prefix}_count_z"] = (logn - logn.rolling(self.news_z_window, min_periods=10).mean()) / \
            logn.rolling(self.news_z_window, min_periods=10).std()
        f[f"{prefix}_sent"] = d["sent"]
        # count-weighted decayed sentiment: days with no news keep the old view, fading
        w = d["n"].astype(float)
        a = 1 - 0.5 ** (1 / self.news_halflife_days)
        num = (d["sent"].fillna(0) * w).ewm(alpha=a, adjust=False).mean()
        den = w.ewm(alpha=a, adjust=False).mean()
        f[f"{prefix}_sent_ewm"] = num / den.replace(0, np.nan)
        f[f"{prefix}_neg_share"] = d["neg_share"]
        for c in d.columns:
            if c.startswith("topic_"):
                f[f"{prefix}_{c}"] = d[c]
                f[f"{prefix}_{c}_5d"] = d[c].rolling(5, min_periods=1).sum()
        return f

    def filing_features(self, idx, times, entity):
        import pandas as pd

        f = pd.DataFrame(index=idx)
        if "sec.8k" in self.store.names():
            tone5, n21 = [], []
            for t in times:
                tone5.append(sum(s.value or 0 for s in self.store.as_of("sec.8k", t, entity, since=t - timedelta(days=7))))
                n21.append(len(self.store.as_of("sec.8k", t, entity, since=t - timedelta(days=30))))
            f["sec_8k_tone_5d"], f["sec_8k_count_21d"] = tone5, n21
        if "sec.form4" in self.store.names():
            f["sec_form4_count_21d"] = [len(self.store.as_of("sec.form4", t, entity, since=t - timedelta(days=30)))
                                        for t in times]
        return f


class SignalView:
    """What a strategy sees inside ``on_data``: ``self.signals``.

    Examples::

        sig = self.signals
        if sig.event_before("event.fomc", expiry) or sig.event_before("event.cpi", expiry):
            return                       # don't sell premium through a macro event
        if sig.feature("vix_term_ratio", 0.9) > 1.0:
            size = 0                     # VIX curve in backwardation: stand aside
        if sig.days_until("event.earnings", entity="AAPL") <= 2: ...
    """

    def __init__(self, store: SignalStore, when: datetime, features=None):
        self.store, self.time, self._features = store, when, features

    def next_event(self, name: str, entity: str = MARKET) -> Signal | None:
        up = self.store.upcoming(name, self.time, entity)
        return up[0] if up else None

    def last_event(self, name: str, entity: str = MARKET) -> Signal | None:
        past = self.store.past(name, self.time, entity)
        return past[-1] if past else None

    def days_until(self, name: str, entity: str = MARKET, trading: bool = True) -> int | None:
        ev = self.next_event(name, entity)
        if ev is None:
            return None
        d = ev.event_time.date()
        return trading_days_between(self.time.date(), d) if trading else (d - self.time.date()).days

    def events_between(self, name: str, start, end, entity: str = MARKET) -> list[Signal]:
        """Known events whose event date falls in [start, end] (dates or datetimes)."""
        s = start if isinstance(start, datetime) else datetime.combine(start, time.min)
        e = end if isinstance(end, datetime) else datetime.combine(end, time.max)
        return [x for x in self.store.as_of(name, self.time, entity) if s <= x.event_time <= e]

    def event_before(self, name: str, until, entity: str = MARKET) -> bool:
        """Is a known event scheduled between now and ``until`` (e.g. an option's expiry)?"""
        return bool([x for x in self.events_between(name, self.time, until, entity) if x.event_time > self.time])

    def value(self, name: str, entity: str = MARKET, default=None):
        return self.store.value(name, self.time, entity, default)

    def news(self, hours: float = 24, entity: str = MARKET) -> list[Signal]:
        return self.store.as_of("news.item", self.time, entity, since=self.time - timedelta(hours=hours))

    def feature(self, name: str, default=None):
        """A precomputed FeatureBuilder column for today (or the last row before today)."""
        if self._features is None or name not in self._features:
            return default
        import pandas as pd

        col = self._features[name]
        col = col.loc[: pd.Timestamp(self.time.date())].dropna()
        return float(col.iloc[-1]) if len(col) else default
