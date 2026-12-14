"""News, events and regime signals, stored point-in-time so they can be backtested.

    from quantdb.signals import SignalStore, market_calendar, FeatureBuilder
    store = SignalStore(market_calendar(date(2019, 1, 1), date(2026, 12, 31)))
    feats = FeatureBuilder(store).build(dates, entity="SPY")

See docs/signals.md.
"""
from .calendar import (cpi_events, earnings_events, fomc_events, is_trading_day, jobs_report_events,
                       load_event_csv, market_calendar, monthly_opex, nyse_holidays, opex_events, vix_expiry)
from .features import FeatureBuilder, SignalView, trading_days_between
from .news import FinBertScorer, LexiconScorer, NewsItem, news_signals, tag_topics
from .regime import regime_features, regime_label, series_signals
from .store import MARKET, Signal, SignalStore, SQLiteSignalStore, to_eastern

__all__ = ["MARKET", "FeatureBuilder", "FinBertScorer", "LexiconScorer", "NewsItem", "SQLiteSignalStore", "Signal",
           "SignalStore", "SignalView", "cpi_events", "earnings_events", "fomc_events", "is_trading_day",
           "jobs_report_events", "load_event_csv", "market_calendar", "monthly_opex", "news_signals",
           "nyse_holidays", "opex_events", "regime_features", "regime_label", "series_signals", "tag_topics",
           "to_eastern", "trading_days_between", "vix_expiry"]
