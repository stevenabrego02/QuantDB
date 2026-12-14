import io
import zipfile
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest

from quantdb import Algorithm, run_backtest
from quantdb.signals import (MARKET, FeatureBuilder, LexiconScorer, NewsItem, Signal, SignalStore, SignalView,
                             SQLiteSignalStore, fomc_events, jobs_report_events, market_calendar, monthly_opex,
                             news_signals, nyse_holidays, series_signals, tag_topics, to_eastern)
from quantdb.signals import sources as src
from quantdb.signals.evaluate import event_study, forward_realized_vol, gate_test, incremental_value
from quantdb.signals.synthetic import synthetic_event_world

D = datetime


# ----------------------------------------------------------------------------- store
def test_as_of_hides_what_was_not_yet_known():
    s = SignalStore([Signal("news.item", "SPY", D(2024, 1, 2, 9), D(2024, 1, 2, 9, 5), -0.5)])
    assert s.as_of("news.item", D(2024, 1, 2, 9, 4), "SPY") == []
    assert len(s.as_of("news.item", D(2024, 1, 2, 9, 5), "SPY")) == 1


def test_revision_visible_only_after_it_was_made():
    s = SignalStore([Signal("macro.x", MARKET, D(2024, 1, 1, 16), D(2024, 1, 2, 9), 1.0),
                     Signal("macro.x", MARKET, D(2024, 1, 1, 16), D(2024, 2, 1, 9), 2.0)])
    assert s.value("macro.x", D(2024, 1, 15)) == 1.0
    assert s.value("macro.x", D(2024, 2, 2)) == 2.0


def test_only_scheduled_events_can_be_known_in_advance():
    Signal("event.fomc", MARKET, D(2024, 1, 31, 14), D(2023, 8, 1), 1.0)
    with pytest.raises(ValueError):
        Signal("news.item", MARKET, D(2024, 1, 31, 14), D(2024, 1, 30), 1.0)


def test_sqlite_roundtrip_and_dedupe(tmp_path):
    db = SQLiteSignalStore(tmp_path / "s.db")
    rows = [Signal("news.item", "aapl", D(2024, 1, 2, 9), D(2024, 1, 2, 9, 5), 0.3, "rss", {"headline": "x"})]
    assert db.add_many(rows) == 1
    assert db.add_many(rows) == 0
    db.close()
    db = SQLiteSignalStore(tmp_path / "s.db")
    got = db.as_of("news.item", D(2024, 1, 3), "AAPL")
    assert got[0].value == 0.3 and got[0].payload["headline"] == "x"


def test_to_eastern():
    assert to_eastern(D(2024, 7, 1, 20, 0)) == D(2024, 7, 1, 16, 0)


# ----------------------------------------------------------------------------- calendar
def test_holidays_and_opex():
    h = nyse_holidays(2026)
    assert date(2026, 4, 3) in h and date(2026, 6, 19) in h and date(2026, 7, 3) in h
    assert monthly_opex(2022, 4) == date(2022, 4, 14)  # Good Friday -> Thursday
    assert monthly_opex(2026, 6) == date(2026, 6, 18)  # Juneteenth -> Thursday
    assert monthly_opex(2024, 3) == date(2024, 3, 15)


def test_fomc_and_jobs_dates():
    ev = fomc_events(date(2024, 1, 1), date(2024, 12, 31))
    assert [e.event_time.date().isoformat() for e in ev][:2] == ["2024-01-31", "2024-03-20"]
    assert all(e.event_time.time() == time(14) for e in ev)
    jobs = {e.event_time.date() for e in jobs_report_events(date(2020, 6, 1), date(2025, 8, 1))}
    assert {date(2020, 7, 2), date(2021, 1, 8), date(2023, 9, 1), date(2025, 7, 3)} <= jobs
    unsched = [e for e in fomc_events(date(2020, 3, 1), date(2020, 3, 31)) if not e.payload["scheduled"]]
    assert unsched and all(e.available_at == e.event_time for e in unsched)


# ----------------------------------------------------------------------------- news
def test_lexicon_and_topics():
    sc = LexiconScorer()
    assert sc.score_one("Stocks rally to record as earnings beat") > 0
    assert sc.score_one("Shares plunge after guidance miss") < 0
    assert sc.score_one("Company did not miss estimates") > 0
    assert "geopolitics" in tag_topics("Missile attack raises fears of wider war")
    assert "trade" in tag_topics("New tariff on imports announced")
    sig = news_signals([NewsItem(D(2024, 1, 2, 9), "Oil jumps as OPEC cuts", tickers=["XOM"])])
    assert sig[0].entity == "XOM" and "energy" in sig[0].payload["topics"]
    assert sig[0].available_at > sig[0].event_time


# ----------------------------------------------------------------------------- features: no look-ahead
def _world():
    return synthetic_event_world("2019-01-01", "2021-12-31", seed=3)


def test_features_do_not_change_when_future_data_is_added():
    mkt, store, _ = _world()
    idx = mkt.index[:400]
    f1 = FeatureBuilder(store).build(idx)
    cut = D.combine(idx[-1].date(), time(16))
    # add data that only became available after the last decision time
    store.add_many(series_signals("regime.vix", pd.Series([99.0], index=[idx[-1]])))  # 16:15 same day
    store.add(Signal("news.item", MARKET, cut, cut + timedelta(minutes=1), -1.0, "x", {"topics": ["credit"]}))
    store.add(Signal("event.fomc", MARKET, cut + timedelta(days=3), cut + timedelta(minutes=1), 1.0))
    f2 = FeatureBuilder(store).build(idx)
    pd.testing.assert_frame_equal(f1, f2)


def test_vix_close_not_visible_at_same_day_decision():
    s = SignalStore(series_signals("regime.vix", pd.Series([20.0, 30.0], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))))
    assert s.value("regime.vix", D(2024, 1, 3, 16)) == 20.0
    assert s.value("regime.vix", D(2024, 1, 4, 16)) == 30.0


def test_signal_view_event_window():
    store = SignalStore(market_calendar(date(2024, 1, 1), date(2024, 12, 31)))
    v = SignalView(store, D(2024, 1, 22, 16))
    assert v.event_before("event.fomc", date(2024, 2, 16))
    assert not v.event_before("event.fomc", date(2024, 1, 30))
    assert v.days_until("event.fomc") == 7


# ----------------------------------------------------------------------------- evaluation
def test_finds_planted_news_signal_and_rejects_placebo():
    mkt, store, placebo = synthetic_event_world("2015-01-01", "2020-12-31", seed=11)
    y = forward_realized_vol(mkt["close"], 5)
    from quantdb.optimize.rl import make_features

    base = make_features(mkt[["close"]])
    real = FeatureBuilder(store).build(mkt.index, groups=("news",))
    fake = FeatureBuilder(placebo).build(mkt.index, groups=("news",))
    r1 = incremental_value(y, base, real, n_placebo=20)
    r2 = incremental_value(y, base, fake, n_placebo=20)
    assert r1.verdict == "adds value" and r1.r2_full > r1.r2_base
    assert r2.verdict != "adds value"


def test_event_study_sees_event_vol():
    mkt, store, _ = synthetic_event_world("2019-01-01", "2024-12-31", seed=11)
    t = event_study(mkt["close"], list(store.iter_all("event.cpi")), window=0)
    assert t.iloc[0]["ratio_vs_all"] > 1.2


def test_gate_test_shapes():
    r = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 600), index=pd.bdate_range("2020-01-01", periods=600))
    out = gate_test(r, pd.Series(True, index=r.index), n_boot=50)
    assert abs(out["sharpe_diff"]) < 1e-12 and out["days_flat"] == 0


# ----------------------------------------------------------------------------- parsers (offline)
def test_parse_rss():
    raw = b"""<rss><channel><item><title>Fed holds rates steady</title><description>x</description>
    <pubDate>Wed, 31 Jan 2024 19:00:00 GMT</pubDate><link>u</link></item></channel></rss>"""
    items = src.parse_rss(raw, "fed_press")
    assert items[0].published_at == D(2024, 1, 31, 14, 0) and items[0].headline == "Fed holds rates steady"


def test_gdelt_daily_summary_from_file():
    def row(quad, gold, arts, tone, a1="USA", a2=""):
        r = [""] * 58
        r[29], r[30], r[33], r[34], r[37], r[47] = str(quad), str(gold), str(arts), str(tone), a1, a2
        return "\t".join(r)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("20240102.export.CSV", "\n".join([row(1, 3.0, 10, 2.0), row(4, -9.0, 30, -6.0, "RUS", "UKR")]))
    s = src.gdelt_daily_summary(date(2024, 1, 2), raw=buf.getvalue())
    assert s["gdelt_conflict_share"] == pytest.approx(0.75)
    assert s["gdelt_tone"] == pytest.approx((20 - 180) / 40)
    sig = src.gdelt_summary_signals([{"day": "20240102", **s}])
    assert all(x.available_at.date() == date(2024, 1, 2) and x.available_at.hour == 23 for x in sig)


# ----------------------------------------------------------------------------- strategy integration
SEEN = {}


class _Probe(Algorithm):
    def initialize(self):
        self.set_start_date(2024, 1, 2)
        self.set_end_date(2024, 2, 29)
        self.add_option("SPY")

    def on_data(self, data):
        SEEN[self.time.date()] = self.signals.days_until("event.fomc")


def test_strategy_reads_signals_point_in_time():
    store = SignalStore(market_calendar(date(2024, 1, 1), date(2024, 12, 31)))
    SEEN.clear()
    run_backtest(_Probe, dataset="synthetic", signals=store)
    assert SEEN[date(2024, 1, 30)] == 1
    # at the 16:00 decision on Jan 31 the 14:00 statement is out; next meeting is Mar 20
    assert SEEN[date(2024, 1, 31)] == trading_days(date(2024, 1, 31), date(2024, 3, 20))


def trading_days(a, b):
    from quantdb.signals import trading_days_between

    return trading_days_between(a, b)
