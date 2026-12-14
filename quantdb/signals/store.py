"""Point-in-time signal store.

Every observation carries two timestamps:

* ``event_time``   - when the thing happened or is scheduled (an FOMC decision, a headline's
                     publish time, the trading day a VIX close belongs to).
* ``available_at`` - the first moment a trader could have known the value. Backtests may only
                     see rows with ``available_at <= decision time``. This is what prevents
                     look-ahead bias: an FOMC date is known months ahead, a headline only once it
                     is published, a VIX close only after 16:15 ET.

Revisions are kept, not overwritten: if a value is re-scored or a data series is revised, add
a new row with a later ``available_at``. ``as_of`` returns what was known then.

All times are naive datetimes in US/Eastern, matching the engine's bar times (close = 16:00).
Use :func:`to_eastern` to convert UTC timestamps from sources like GDELT or EDGAR.

Two backends share one API: in memory (tests, research) and SQLite (persistent history you
build up daily with ``python -m quantdb.signals collect``).
"""
from __future__ import annotations

import bisect
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Iterable, Iterator

try:
    from zoneinfo import ZoneInfo

    _ET = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - Windows without the tzdata package
    _ET = None

MARKET = "MARKET"  # entity for market-wide signals (VIX, macro events, global news)


def to_eastern(ts: datetime) -> datetime:
    """Convert an aware (or naive-UTC) datetime to naive US/Eastern."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    if _ET is None:
        raise RuntimeError("time zone data missing: pip install tzdata")
    return ts.astimezone(_ET).replace(tzinfo=None)


def as_datetime(v, default_time: time = time(0, 0)) -> datetime:
    if isinstance(v, datetime):
        return v
    if isinstance(v, date):
        return datetime.combine(v, default_time)
    s = str(v).strip()
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return datetime.combine(date.fromisoformat(s[:10]), default_time)


@dataclass(frozen=True)
class Signal:
    name: str  # e.g. "event.fomc", "regime.vix", "news.sentiment", "sec.8k"
    entity: str  # ticker, or MARKET
    event_time: datetime
    available_at: datetime
    value: float | None = None
    source: str = ""
    payload: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        if self.available_at < self.event_time and not self.name.startswith("event."):
            # only scheduled events may be known before they happen
            raise ValueError(f"{self.name}: available_at {self.available_at} is before event_time "
                             f"{self.event_time}; only scheduled 'event.*' signals can be known in advance")


class SignalStore:
    """In-memory point-in-time store. Subclassed by :class:`SQLiteSignalStore`."""

    def __init__(self, signals: Iterable[Signal] = ()):
        self._rows: dict[tuple[str, str], list[Signal]] = {}
        self._sorted: dict[tuple[str, str], tuple[list[datetime], list[Signal]]] = {}
        self.add_many(signals)

    # -- writing --------------------------------------------------------------------------
    def add(self, s: Signal) -> None:
        self._rows.setdefault((s.name, s.entity.upper()), []).append(s)
        self._sorted.pop((s.name, s.entity.upper()), None)

    def add_many(self, signals: Iterable[Signal]) -> int:
        n = 0
        for s in signals:
            self.add(s)
            n += 1
        return n

    # -- reading --------------------------------------------------------------------------
    def names(self) -> list[str]:
        return sorted({k[0] for k in self._keys()})

    def entities(self, name: str | None = None) -> list[str]:
        return sorted({k[1] for k in self._keys() if name is None or k[0] == name})

    def _keys(self):
        return self._rows.keys()

    def _load(self, name: str, entity: str) -> list[Signal]:
        return self._rows.get((name, entity.upper()), [])

    def _index(self, name: str, entity: str):
        key = (name, entity.upper())
        if key not in self._sorted:
            rows = sorted(self._load(name, entity), key=lambda s: (s.available_at, s.event_time))
            self._sorted[key] = ([s.available_at for s in rows], rows)
        return self._sorted[key]

    def as_of(self, name: str, when: datetime, entity: str = MARKET, since: datetime | None = None) -> list[Signal]:
        """Everything known at ``when`` (optionally only rows that became known after ``since``)."""
        avail, rows = self._index(name, entity)
        hi = bisect.bisect_right(avail, when)
        lo = bisect.bisect_right(avail, since) if since is not None else 0
        return rows[lo:hi]

    def latest(self, name: str, when: datetime, entity: str = MARKET) -> Signal | None:
        """Most recent observation known at ``when`` (latest event_time; latest revision wins)."""
        known = self.as_of(name, when, entity)
        if not known:
            return None
        best: dict[datetime, Signal] = {}
        for s in known:  # sorted by available_at, so later revisions overwrite
            best[s.event_time] = s
        return best[max(best)]

    def value(self, name: str, when: datetime, entity: str = MARKET, default: float | None = None) -> float | None:
        s = self.latest(name, when, entity)
        return s.value if s is not None and s.value is not None else default

    def upcoming(self, name: str, when: datetime, entity: str = MARKET) -> list[Signal]:
        """Scheduled events already known at ``when`` whose event_time is after ``when``."""
        return sorted((s for s in self.as_of(name, when, entity) if s.event_time > when),
                      key=lambda s: s.event_time)

    def past(self, name: str, when: datetime, entity: str = MARKET) -> list[Signal]:
        return sorted((s for s in self.as_of(name, when, entity) if s.event_time <= when),
                      key=lambda s: s.event_time)

    def iter_all(self, name: str | None = None) -> Iterator[Signal]:
        for (n, e) in list(self._keys()):
            if name is None or n == name:
                yield from self._load(n, e)

    def __len__(self) -> int:
        return sum(1 for _ in self.iter_all())

    def to_frame(self, name: str | None = None):
        import pandas as pd

        return pd.DataFrame([{"name": s.name, "entity": s.entity, "event_time": s.event_time,
                              "available_at": s.available_at, "value": s.value, "source": s.source,
                              **{f"p_{k}": v for k, v in s.payload.items() if not isinstance(v, (list, dict))}}
                             for s in self.iter_all(name)])


class SQLiteSignalStore(SignalStore):
    """Persistent store. Default file: ``~/.quantdb/signals.db``. Re-adding an identical row is a no-op."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS signals (
        name TEXT NOT NULL, entity TEXT NOT NULL, event_time TEXT NOT NULL, available_at TEXT NOT NULL,
        value REAL, source TEXT, payload TEXT, ingested_at TEXT NOT NULL,
        UNIQUE(name, entity, event_time, available_at, source));
    CREATE INDEX IF NOT EXISTS ix_signals ON signals(name, entity, available_at);
    """

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else Path.home() / ".quantdb" / "signals.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.executescript(self.SCHEMA)
        self._cache: dict[tuple[str, str], list[Signal]] = {}
        super().__init__()

    def add(self, s: Signal) -> None:
        self.add_many([s])

    def add_many(self, signals: Iterable[Signal]) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        rows = [(s.name, s.entity.upper(), s.event_time.isoformat(), s.available_at.isoformat(), s.value, s.source,
                 json.dumps(s.payload, default=str) if s.payload else None, now) for s in signals]
        if not rows:
            return 0
        before = self.db.total_changes
        self.db.executemany("INSERT OR IGNORE INTO signals VALUES (?,?,?,?,?,?,?,?)", rows)
        self.db.commit()
        for r in rows:
            self._cache.pop((r[0], r[1]), None)
            self._sorted.pop((r[0], r[1]), None)
        return self.db.total_changes - before

    def _keys(self):
        return [tuple(r) for r in self.db.execute("SELECT DISTINCT name, entity FROM signals")]

    def _load(self, name: str, entity: str) -> list[Signal]:
        key = (name, entity.upper())
        if key not in self._cache:
            cur = self.db.execute("SELECT event_time, available_at, value, source, payload FROM signals "
                                  "WHERE name=? AND entity=?", key)
            self._cache[key] = [Signal(name, key[1], datetime.fromisoformat(e), datetime.fromisoformat(a), v, src or "",
                                       json.loads(p) if p else {}) for e, a, v, src, p in cur]
        return self._cache[key]

    def close(self) -> None:
        self.db.close()
