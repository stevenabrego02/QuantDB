"""Free data fetchers for the signal layer. All use only the standard library (plus pandas).

What history each one really gives you (be honest with yourself about this):

| Source | What | History | Notes |
|---|---|---|---|
| CBOE index CSVs | VIX, VIX3M, VIX9D, VVIX daily | VIX 1990+, VIX3M 2007+, VIX9D 2011+ | free, no key |
| FRED | HY OAS, 10y-2y, EPU daily, VIX | decades | fredgraph CSV needs no key; release dates need a free key |
| GPR index | geopolitical risk, daily | 1985+ | Caldara & Iacoviello, download the file |
| GDELT 1.0 daily event files | global events, tone, Goldstein conflict score | 2013+ daily (1979+ monthly) | ~5-15 MB per day; BigQuery is easier for a long backfill |
| GDELT DOC 2.0 API | headline tone / volume timelines for any query | rolling ~3 months only | good for live use, not backtests |
| SEC EDGAR | 8-K items, earnings (Item 2.02), Form 4 | 2001+ | needs a User-Agent with your contact |
| RSS (Yahoo, Fed, SEC...) | headlines | only the latest items | archive them daily to build your own history |

There is no free, long, point-in-time, ticker-level *headline* archive. For backtests use the
index-style series (EPU, GPR, GDELT tone and conflict) plus filings; use per-ticker headline
sentiment live, and record it daily so it becomes backtestable over time.
"""
from __future__ import annotations

import csv
import io
import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, datetime, time, timedelta
from email.utils import parsedate_to_datetime

from .news import NewsItem
from .store import MARKET, Signal, to_eastern

UA = "QuantDB/0.1 (research)"


def _get(url: str, headers: dict | None = None, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# --------------------------------------------------------------------------- CBOE / FRED

CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{sym}_History.csv"


def cboe_index_history(symbol: str = "VIX"):
    """Daily closes for a CBOE index (VIX, VIX3M, VIX9D, VVIX, SKEW...) as a pandas Series."""
    import pandas as pd

    df = pd.read_csv(io.BytesIO(_get(CBOE_URL.format(sym=symbol.upper()))))
    df.columns = [c.strip().upper() for c in df.columns]
    col = "CLOSE" if "CLOSE" in df else [c for c in df.columns if c != "DATE"][-1]
    s = pd.Series(df[col].astype(float).values, index=pd.to_datetime(df["DATE"]), name=symbol.lower())
    return s.sort_index()


def fred_series(series_id: str):
    """Latest-vintage FRED series via the keyless fredgraph CSV. NOTE: latest vintage, so revised
    series (GDP, payrolls) leak revisions; market series (spreads, VIX, EPU) are not revised."""
    import pandas as pd

    df = pd.read_csv(io.BytesIO(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}")))
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.dropna().rename(series_id)


FRED_RELEASES = {"cpi": 10, "jobs": 50, "gdp": 53, "pce": 54, "ppi": 46, "retail_sales": 9, "jolts": 192}


def fred_release_dates(release: str | int, api_key: str | None = None, start: date | None = None) -> list[Signal]:
    """Exact historical (and scheduled future) release dates, e.g. ``fred_release_dates("cpi")``.
    Free key: https://fred.stlouisfed.org/docs/api/api_key.html (or env FRED_API_KEY)."""
    key = api_key or os.environ.get("FRED_API_KEY")
    if not key:
        raise ValueError("set FRED_API_KEY (free) to fetch exact release dates")
    rid = FRED_RELEASES.get(str(release), release)
    name = release if isinstance(release, str) else f"release_{rid}"
    q = urllib.parse.urlencode({"release_id": rid, "api_key": key, "file_type": "json", "limit": 10000,
                                "include_release_dates_with_no_data": "true",
                                "realtime_start": (start or date(2000, 1, 1)).isoformat(), "realtime_end": "9999-12-31"})
    data = json.loads(_get(f"https://api.stlouisfed.org/fred/release/dates?{q}"))
    out = []
    for r in data.get("release_dates", []):
        d = date.fromisoformat(r["date"])
        et = datetime.combine(d, time(8, 30))
        out.append(Signal(f"event.{name}", MARKET, et, et - timedelta(days=180), 1.0, "fred-release",
                          {"approx": False}))  # GUESS: BLS/BEA publish schedules about a year ahead
    return out


def gpr_daily(path_or_url: str = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"):
    """Daily Geopolitical Risk index (GPRD column). The URL is a GUESS from the GPR site; if it
    moves, download the daily file manually and pass its path. Needs ``xlrd`` for .xls."""
    import pandas as pd

    df = pd.read_excel(path_or_url)
    dcol = next(c for c in df.columns if str(c).lower() in ("date", "day"))
    return pd.Series(df["GPRD"].astype(float).values, index=pd.to_datetime(df[dcol]), name="gpr").sort_index()


# --------------------------------------------------------------------------- GDELT

GDELT_DAILY = "http://data.gdeltproject.org/events/{d:%Y%m%d}.export.CSV.zip"
# GDELT 1.0 event export columns used here (0-based)
_G_ROOT, _G_QUAD, _G_GOLD, _G_ARTICLES, _G_TONE, _G_A1CC, _G_A2CC = 28, 29, 30, 33, 34, 37, 47


def gdelt_daily_summary(d: date, raw: bytes | None = None) -> dict:
    """Aggregate one GDELT 1.0 daily event file (events *added* that day) into global factors:
    article-weighted tone, mean Goldstein (-10 conflict .. +10 cooperation), conflict share
    (QuadClass 3-4), material-conflict article count, and US-involved conflict share."""
    raw = raw if raw is not None else _get(GDELT_DAILY.format(d=d), timeout=120)
    zf = zipfile.ZipFile(io.BytesIO(raw))
    n = arts = tone_w = gold_w = conflict = material = us_conf = us_all = 0.0
    with zf.open(zf.namelist()[0]) as fh:
        for row in csv.reader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"), delimiter="\t"):
            try:
                a = float(row[_G_ARTICLES] or 0)
                quad = int(row[_G_QUAD])
                tone, gold = float(row[_G_TONE]), float(row[_G_GOLD] or 0)
            except (ValueError, IndexError):
                continue
            n += 1
            arts += a
            tone_w += tone * a
            gold_w += gold * a
            if quad >= 3:
                conflict += a
            if quad == 4:
                material += a
            if "USA" in (row[_G_A1CC], row[_G_A2CC]):
                us_all += a
                us_conf += a if quad >= 3 else 0
    if arts == 0:
        return {}
    return {"gdelt_events": n, "gdelt_tone": tone_w / arts, "gdelt_goldstein": gold_w / arts,
            "gdelt_conflict_share": conflict / arts, "gdelt_material_conflict": material,
            "gdelt_us_conflict_share": us_conf / us_all if us_all else 0.0}


GDELT_BIGQUERY_SQL = """
-- Run in BigQuery (free tier: 1 TB of queries a month); export the result as CSV and load it with
-- gdelt_summary_signals(pandas.read_csv(...)). DATEADDED is when GDELT ingested the event, which is
-- the point-in-time date; SQLDATE can refer to older events and would leak.
SELECT CAST(DIV(DATEADDED, 1) AS INT64) AS day,
  COUNT(*) AS gdelt_events,
  SUM(AvgTone * NumArticles) / SUM(NumArticles) AS gdelt_tone,
  SUM(GoldsteinScale * NumArticles) / SUM(NumArticles) AS gdelt_goldstein,
  SUM(IF(QuadClass >= 3, NumArticles, 0)) / SUM(NumArticles) AS gdelt_conflict_share,
  SUM(IF(QuadClass = 4, NumArticles, 0)) AS gdelt_material_conflict
FROM `gdelt-bq.full.events`
WHERE DATEADDED >= 20150101
GROUP BY day ORDER BY day
"""


def gdelt_summary_signals(rows, available: time = time(23, 59)) -> list[Signal]:
    """``rows``: iterable of dicts or a DataFrame with ``day`` (YYYYMMDD or date) and gdelt_* columns.
    A day's file is complete just after midnight UTC (~19:00-20:00 ET), so it is usable for the
    *next* trading day's decision (available 23:59 ET, GUESS-conservative)."""
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    out = []
    for r in rows:
        d = r["day"]
        d = date(int(str(d)[:4]), int(str(d)[4:6]), int(str(d)[6:8])) if str(d).isdigit() else date.fromisoformat(str(d)[:10])
        for k, v in r.items():
            if k.startswith("gdelt_") and v is not None:
                out.append(Signal(f"global.{k[6:]}", MARKET, datetime.combine(d, time(23, 0)),
                                  datetime.combine(d, available), float(v), "gdelt"))
    return out


def gdelt_doc_timeline(query: str, mode: str = "timelinetone", timespan: str = "3months"):
    """GDELT DOC 2.0 API timeline (``timelinetone`` or ``timelinevolraw``) for a query such as
    ``'(tariff OR sanctions) sourcecountry:US'``. Only covers roughly the last 3 months."""
    import pandas as pd

    q = urllib.parse.urlencode({"query": query, "mode": mode, "timespan": timespan, "format": "json"})
    data = json.loads(_get(f"https://api.gdeltproject.org/api/v2/doc/doc?{q}"))
    pts = data["timeline"][0]["data"] if data.get("timeline") else []
    idx = [to_eastern(datetime.strptime(p["date"], "%Y%m%dT%H%M%SZ")) for p in pts]
    return pd.Series([float(p["value"]) for p in pts], index=pd.DatetimeIndex(idx), name=mode)


# --------------------------------------------------------------------------- SEC EDGAR

def _sec_headers() -> dict:
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise ValueError("SEC requires a User-Agent with contact info: set SEC_USER_AGENT='Your Name you@example.com'")
    return {"User-Agent": ua}


_CIK: dict[str, int] = {}


def ticker_to_cik(ticker: str) -> int:
    if not _CIK:
        data = json.loads(_get("https://www.sec.gov/files/company_tickers.json", _sec_headers()))
        _CIK.update({v["ticker"].upper(): int(v["cik_str"]) for v in data.values()})
    return _CIK[ticker.upper()]


# 8-K items with a known directional skew (GUESS weights, for a simple filing-tone feature)
EIGHT_K_ITEMS = {"1.01": 0.2, "1.02": -0.2, "1.03": -1.0, "2.02": 0.0, "2.05": -0.3, "2.06": -0.6, "3.01": -0.6,
                 "4.01": -0.3, "4.02": -1.0, "5.02": -0.2, "7.01": 0.0, "8.01": 0.0}


def edgar_filings(ticker: str, forms=("8-K", "4", "10-Q", "10-K")) -> list[Signal]:
    """Filings with their acceptance time (when the market could first see them).
    GUESS: EDGAR ``acceptanceDateTime`` is Eastern time despite its 'Z' suffix."""
    t = ticker.upper()
    cik = ticker_to_cik(t)
    base = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    sub = json.loads(_get(base, _sec_headers()))
    blocks = [sub["filings"]["recent"]]
    for f in sub["filings"].get("files", []):
        blocks.append(json.loads(_get(f"https://data.sec.gov/submissions/{f['name']}", _sec_headers())))
    out = []
    for b in blocks:
        for i, form in enumerate(b["form"]):
            if form not in forms:
                continue
            acc = b["acceptanceDateTime"][i]
            ts = datetime.fromisoformat(acc.replace("Z", "")[:19]) if acc else datetime.combine(
                date.fromisoformat(b["filingDate"][i]), time(17, 30))
            items = [x.strip() for x in (b.get("items", [""] * len(b["form"]))[i] or "").split(",") if x.strip()]
            name = {"8-K": "sec.8k", "4": "sec.form4", "10-Q": "sec.10q", "10-K": "sec.10k"}[form]
            tone = sum(EIGHT_K_ITEMS.get(x, 0.0) for x in items) if form == "8-K" else None
            out.append(Signal(name, t, ts, ts, tone if tone is not None else 1.0, "edgar",
                              {"items": items, "accession": b["accessionNumber"][i]}))
    return out


def edgar_earnings(ticker: str, lead_days: int = 14) -> list[Signal]:
    """Earnings dates from 8-K Item 2.02 filings. The filing is the announcement; its date is
    assumed known ``lead_days`` ahead (GUESS). An 8-K accepted after 16:00 is an after-close report."""
    out = []
    for s in edgar_filings(ticker, forms=("8-K",)):
        if "2.02" in s.payload.get("items", []):
            when = "amc" if s.event_time.time() >= time(16, 0) else "bmo" if s.event_time.time() < time(9, 30) else "dmh"
            out.append(Signal("event.earnings", s.entity, s.event_time, s.event_time - timedelta(days=lead_days), 1.0,
                              "edgar-8k-2.02", {"when": when, "lead_assumed": True}))
    return out


# --------------------------------------------------------------------------- RSS

RSS_FEEDS = {
    "yahoo_ticker": "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
    "fed_press": "https://www.federalreserve.gov/feeds/press_all.xml",
    "sec_press": "https://www.sec.gov/news/pressreleases.rss",
    "bls_releases": "https://www.bls.gov/feed/bls_latest.rss",
    "cnbc_top": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
    "cnbc_world": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362",
    "marketwatch_top": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
}  # GUESS: feed URLs change; check them when collection returns nothing


def parse_rss(raw: bytes, source: str = "", tickers: list[str] | None = None) -> list[NewsItem]:
    root = ET.fromstring(raw)
    items = []
    ns_atom = "{http://www.w3.org/2005/Atom}"
    for it in root.iter("item"):
        pub = it.findtext("pubDate") or it.findtext("{http://purl.org/dc/elements/1.1/}date")
        if not pub:
            continue
        try:
            ts = parsedate_to_datetime(pub)
        except (TypeError, ValueError):
            ts = datetime.fromisoformat(pub.replace("Z", "+00:00"))
        items.append(NewsItem(to_eastern(ts), (it.findtext("title") or "").strip(),
                              (it.findtext("description") or "").strip()[:500], source, list(tickers or []),
                              it.findtext("link") or ""))
    for it in root.iter(f"{ns_atom}entry"):
        pub = it.findtext(f"{ns_atom}updated") or it.findtext(f"{ns_atom}published")
        if pub:
            items.append(NewsItem(to_eastern(datetime.fromisoformat(pub.replace("Z", "+00:00"))),
                                  (it.findtext(f"{ns_atom}title") or "").strip(), "", source, list(tickers or [])))
    return items


def fetch_rss(name_or_url: str, ticker: str | None = None) -> list[NewsItem]:
    url = RSS_FEEDS.get(name_or_url, name_or_url).format(ticker=ticker or "")
    return parse_rss(_get(url), source=name_or_url, tickers=[ticker] if ticker else None)
