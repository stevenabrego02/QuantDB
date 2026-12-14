"""News items, sentiment scoring and global-event topic tagging.

A news item becomes usable ``processing_delay`` after it is published (fetching and scoring take
time; default 5 minutes, GUESS). Each scored item is stored as a ``news.item`` signal with the
sentiment in ``value`` and the headline, topics and source in ``payload``; aggregation into daily
features happens in ``features.py``.

Scorers
- ``LexiconScorer`` (default, no dependencies): a small finance word list with negation handling.
  Fast and transparent, but crude. Swap in the Loughran-McDonald dictionary (free for
  non-commercial use, sraf.nd.edu) with ``LexiconScorer.from_lm_csv``.
- ``FinBertScorer``: ProsusAI/finbert via ``transformers`` (``pip install quantdb[nlp]``), about
  400 MB download, CPU is fine for a few thousand headlines a day. Score = P(positive) - P(negative).

Topics are keyword tags for the global events a macro desk watches (war, tariffs, sanctions, oil,
banking stress, pandemic, elections, central banks...). Topic counts become features such as
``news_topic_geopolitics``; they measure attention, which tends to move volatility more reliably
than sentiment moves direction.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterable, Protocol

from .store import MARKET, Signal

POSITIVE = set("""beat beats exceeded exceeds surge surged soar soared rally rallied record gain gains gained jump jumped
rise rises rose strong stronger strength upgrade upgraded outperform raise raised raises boost boosted growth
profit profitable optimism optimistic recover recovery rebound rebounded expand expansion approve approved
approval win wins won breakthrough bullish robust easing ceasefire truce deal agreement accord eases cools
cooling""".split())
NEGATIVE = set("""miss missed misses plunge plunged plunges tumble tumbled slump slumped crash crashed fall falls fell
drop dropped decline declined declines weak weaker weakness downgrade downgraded underperform cut cuts loss
losses lawsuit sued probe investigation fraud default defaulted bankruptcy bankrupt recall warning warns warned
fear fears concern concerns risk risks volatile volatility selloff sell-off layoffs layoff fired resign resigned
war attack attacks strike strikes missile invasion sanctions tariff tariffs recession inflation hotter crisis
collapse collapsed contagion halt halted shutdown bearish slowdown escalation escalates hike hikes""".split())
NEGATORS = {"not", "no", "never", "without", "less", "fails", "failed", "despite"}

TOPICS = {
    "geopolitics": ["war", "invasion", "missile", "military", "troops", "nato", "ceasefire", "conflict", "attack",
                    "terror", "israel", "iran", "ukraine", "russia", "taiwan", "north korea", "escalation"],
    "trade": ["tariff", "trade war", "export controls", "import", "sanction", "embargo", "wto", "trade deal"],
    "central_bank": ["fed ", "federal reserve", "fomc", "powell", "rate hike", "rate cut", "ecb", "boj",
                     "bank of japan", "bank of england", "quantitative", "balance sheet"],
    "inflation": ["inflation", "cpi", "pce", "prices rose", "wage growth", "consumer prices"],
    "labor": ["jobs report", "payrolls", "unemployment", "jobless claims", "layoffs", "hiring"],
    "energy": ["oil", "opec", "crude", "natural gas", "gasoline", "brent", "wti"],
    "credit": ["bank failure", "default", "bankruptcy", "credit spread", "downgrade", "liquidity", "bailout",
               "contagion", "deposit"],
    "politics": ["election", "congress", "senate", "white house", "debt ceiling", "government shutdown",
                 "impeach", "executive order", "supreme court"],
    "health": ["pandemic", "covid", "outbreak", "virus", "lockdown", "who "],
    "disaster": ["earthquake", "hurricane", "wildfire", "flood", "cyberattack", "outage"],
}


@dataclass
class NewsItem:
    published_at: datetime  # naive US/Eastern
    headline: str
    summary: str = ""
    source: str = ""
    tickers: list[str] = field(default_factory=list)
    url: str = ""

    @property
    def text(self) -> str:
        return f"{self.headline}. {self.summary}".strip()


class Scorer(Protocol):
    name: str

    def score(self, texts: list[str]) -> list[float]: ...


_TOKEN = re.compile(r"[a-z][a-z\-']*")


class LexiconScorer:
    name = "lexicon"

    def __init__(self, positive: Iterable[str] = POSITIVE, negative: Iterable[str] = NEGATIVE):
        self.pos, self.neg = set(positive), set(negative)

    @classmethod
    def from_lm_csv(cls, path) -> "LexiconScorer":
        """Loughran-McDonald master dictionary CSV (columns Word, Positive, Negative)."""
        pos, neg = set(), set()
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                w = r["Word"].lower()
                if r.get("Positive", "0") not in ("0", ""):
                    pos.add(w)
                if r.get("Negative", "0") not in ("0", ""):
                    neg.add(w)
        return cls(pos, neg)

    def score_one(self, text: str) -> float:
        toks = _TOKEN.findall(text.lower())
        p = n = 0
        for i, t in enumerate(toks):
            sign = 1 if t in self.pos else -1 if t in self.neg else 0
            if sign and any(w in NEGATORS for w in toks[max(0, i - 3):i]):
                sign = -sign
            p += sign > 0
            n += sign < 0
        return 0.0 if p + n == 0 else (p - n) / (p + n)

    def score(self, texts: list[str]) -> list[float]:
        return [self.score_one(t) for t in texts]


class FinBertScorer:
    name = "finbert"

    def __init__(self, model: str = "ProsusAI/finbert", batch_size: int = 32, device: int = -1):
        from transformers import pipeline  # optional dependency

        self.pipe = pipeline("text-classification", model=model, top_k=None, device=device, truncation=True)
        self.batch_size = batch_size

    def score(self, texts: list[str]) -> list[float]:
        out = []
        for i in range(0, len(texts), self.batch_size):
            for res in self.pipe(texts[i:i + self.batch_size]):
                p = {r["label"].lower(): r["score"] for r in res}
                out.append(p.get("positive", 0.0) - p.get("negative", 0.0))
        return out


def tag_topics(text: str) -> list[str]:
    t = f" {text.lower()} "
    return [k for k, words in TOPICS.items() if any(w in t for w in words)]


def news_signals(items: Iterable[NewsItem], scorer: Scorer | None = None,
                 processing_delay: timedelta = timedelta(minutes=5)) -> list[Signal]:
    items = list(items)
    if not items:
        return []
    scorer = scorer or LexiconScorer()
    scores = scorer.score([it.text for it in items])
    out = []
    for it, s in zip(items, scores):
        payload = {"headline": it.headline[:300], "topics": tag_topics(it.text), "src": it.source,
                   "scorer": scorer.name, "url": it.url}
        for ent in (it.tickers or [MARKET]):
            out.append(Signal("news.item", ent.upper(), it.published_at, it.published_at + processing_delay,
                              float(s), it.source or "news", payload))
    return out
