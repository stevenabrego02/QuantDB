"""Volatility signals computable from daily EOD bars and option chains.

Everything here works on end-of-day data (DoltHub post-no-preference/options,
2019+). Nothing assumes intraday data.
"""
from __future__ import annotations

import math
import datetime as dt
from collections import deque
from typing import Iterable, Sequence


from . import compat as C


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0

def _var(xs, ddof: int = 0) -> float:
    xs = list(xs)
    if len(xs) <= ddof:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - ddof)

def _logret(prices) -> list[float]:
    p = list(prices)
    return [math.log(b / a) for a, b in zip(p, p[1:])]

TRADING_DAYS = 252.0


# ---- Black-Scholes (fallback when a chain lacks greeks) ---------------------

def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def _npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def bs_price(S, K, T, sigma, r=0.0, q=0.0, call=True) -> float:
    if T <= 0 or sigma <= 0:
        return max(0.0, (S - K) if call else (K - S))
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    if call:
        return S * math.exp(-q * T) * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * math.exp(-q * T) * _ncdf(-d1)

def bs_greeks(S, K, T, sigma, r=0.0, q=0.0, call=True) -> dict:
    T = max(T, 1e-6)
    sigma = max(sigma, 1e-4)
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    dq = math.exp(-q * T)
    delta = dq * _ncdf(d1) if call else dq * (_ncdf(d1) - 1.0)
    gamma = dq * _npdf(d1) / (S * sq)
    vega = S * dq * _npdf(d1) * math.sqrt(T) / 100.0  # per vol point
    theta_c = (-S * dq * _npdf(d1) * sigma / (2 * math.sqrt(T))
               - r * K * math.exp(-r * T) * _ncdf(d2) + q * S * dq * _ncdf(d1))
    theta_p = (-S * dq * _npdf(d1) * sigma / (2 * math.sqrt(T))
               + r * K * math.exp(-r * T) * _ncdf(-d2) - q * S * dq * _ncdf(-d1))
    return {"delta": delta, "gamma": gamma, "vega": vega,
            "theta": (theta_c if call else theta_p) / 365.0}


# ---- realized volatility ---------------------------------------------------

def close_to_close(closes: Sequence[float], window: int) -> float | None:
    c = list(closes)[-(window + 1):]
    if len(c) < window + 1:
        return None
    r = _logret(c)
    return math.sqrt(_mean(x * x for x in r) * TRADING_DAYS)

def parkinson(highs, lows, window: int) -> float | None:
    h = list(highs)[-window:]; l = list(lows)[-window:]
    if len(h) < window:
        return None
    x = [math.log(a / b) ** 2 for a, b in zip(h, l)]
    return math.sqrt(_mean(x) / (4 * math.log(2)) * TRADING_DAYS)

def yang_zhang(opens, highs, lows, closes, window: int) -> float | None:
    """Yang-Zhang (2000) estimator: handles overnight gaps, uses OHLC only."""
    if len(closes) < window + 1:
        return None
    lg = lambda xs: [math.log(x) for x in xs]
    o = lg(list(opens)[-window:]); h = lg(list(highs)[-window:])
    l = lg(list(lows)[-window:]); c = lg(list(closes)[-window:])
    pc = lg(list(closes)[-(window + 1):-1])
    on = [a - b for a, b in zip(o, pc)]
    oc = [a - b for a, b in zip(c, o)]
    rs = [(hh - cc) * (hh - oo) + (ll - cc) * (ll - oo) for oo, hh, ll, cc in zip(o, h, l, c)]
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    var = _var(on, 1) + k * _var(oc, 1) + (1 - k) * _mean(rs)
    return float(math.sqrt(max(var, 0.0) * TRADING_DAYS))

def ewma_vol(closes: Sequence[float], lam: float = 0.94) -> float | None:
    c = list(closes)
    if len(c) < 10:
        return None
    r = _logret(c)
    var = _var(r[:20])
    for x in r:
        var = lam * var + (1 - lam) * x * x
    return float(math.sqrt(var * TRADING_DAYS))

def har_forecast(closes: Sequence[float], horizon_days: int = 21) -> float | None:
    """HAR-RV style forecast (Corsi 2009) using daily squared returns.

    Without intraday data we cannot build true realized variance, so daily
    squared returns stand in for RV. The coefficients are fixed, widely quoted
    typical in-sample magnitudes, damped on the noisy daily term because a
    single squared daily return is a poor RV proxy (a GUESS; refit on real data):
    RV_f = 0.10*LR + 0.20*RV_d + 0.35*RV_w + 0.35*RV_m in variance terms, with the
    constant scaled to the long-run mean.
    """
    c = list(closes)
    if len(c) < 64:
        return None
    r2 = [x * x * TRADING_DAYS for x in _logret(c)]
    rv_d = r2[-1]
    rv_w = _mean(r2[-5:])
    rv_m = _mean(r2[-22:])
    long_run = _mean(r2[-252:])
    var = 0.10 * long_run + 0.20 * rv_d + 0.35 * rv_w + 0.35 * rv_m
    # mean-revert toward long run over the forecast horizon
    w = math.exp(-horizon_days / 63.0)
    var = w * var + (1 - w) * long_run
    return float(math.sqrt(max(var, 1e-8)))


class PriceHistory:
    """Rolling OHLC store; feed once per day."""

    def __init__(self, maxlen: int = 400):
        self.o, self.h, self.l, self.c = (deque(maxlen=maxlen) for _ in range(4))
        self.dates: deque = deque(maxlen=maxlen)

    def update(self, date, ohlc) -> None:
        if self.dates and self.dates[-1] == date:
            return
        o, h, l, c = ohlc
        self.o.append(o); self.h.append(h); self.l.append(l); self.c.append(c)
        self.dates.append(date)

    def __len__(self):
        return len(self.c)

    def rv(self, window: int, method: str = "yang_zhang") -> float | None:
        if method == "close":
            return close_to_close(list(self.c), window)
        if method == "parkinson":
            return parkinson(list(self.h), list(self.l), window)
        if method == "ewma":
            return ewma_vol(list(self.c))
        return yang_zhang(list(self.o), list(self.h), list(self.l), list(self.c), window)

    def forecast(self, horizon: int, method: str = "har") -> float | None:
        if method == "har":
            return har_forecast(list(self.c), horizon)
        if method == "ewma":
            return ewma_vol(list(self.c))
        return self.rv(horizon, method)

    def returns(self, n: int) -> list[float]:
        return _logret(list(self.c)[-(n + 1):])


class RollingStat:
    """Rolling z-score / percentile of a daily signal."""

    def __init__(self, window: int = 252):
        self.x: deque = deque(maxlen=window)

    def add(self, v: float | None) -> None:
        if v is not None and v == v:
            self.x.append(float(v))

    def ready(self, min_n: int = 40) -> bool:
        return len(self.x) >= min_n

    def zscore(self, v: float) -> float | None:
        if len(self.x) < 20:
            return None
        sd = math.sqrt(_var(self.x))
        return (v - _mean(self.x)) / sd if sd > 1e-12 else 0.0

    def rank(self, v: float) -> float | None:
        """IV-rank style: (v - min) / (max - min), 0..1."""
        if len(self.x) < 20:
            return None
        lo, hi = min(self.x), max(self.x)
        return (v - lo) / (hi - lo) if hi > lo else 0.5

    def percentile(self, v: float) -> float | None:
        if len(self.x) < 20:
            return None
        return _mean(1.0 if x <= v else 0.0 for x in self.x)


# ---- implied-vol surface reads from a chain ----------------------------------

def _contract_iv(c, S: float, today: dt.date) -> float | None:
    iv = C.c_iv(c)
    if iv is not None:
        return iv
    # invert mid price if IV missing (bisection, no scipy)
    T = max(C.c_dte(c, today), 0) / 365.0
    m = C.c_mid(c)
    if T <= 0 or m <= 0:
        return None
    lo, hi = 1e-3, 5.0
    call = C.c_is_call(c)
    K = C.c_strike(c)
    if m < bs_price(S, K, T, lo, call=call) or m > bs_price(S, K, T, hi, call=call):
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if bs_price(S, K, T, mid, call=call) > m:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)

def contract_delta(c, S: float, today: dt.date) -> float:
    d = C.c_greek(c, "delta")
    if d != 0.0:
        return d
    iv = _contract_iv(c, S, today) or 0.3
    T = max(C.c_dte(c, today), 1) / 365.0
    return bs_greeks(S, C.c_strike(c), T, iv, call=C.c_is_call(c))["delta"]

def contract_greeks(c, S: float, today: dt.date) -> dict:
    g = {k: C.c_greek(c, k) for k in ("delta", "gamma", "vega", "theta")}
    if g["gamma"] == 0.0 or g["vega"] == 0.0:
        iv = _contract_iv(c, S, today) or 0.3
        T = max(C.c_dte(c, today), 1) / 365.0
        bs = bs_greeks(S, C.c_strike(c), T, iv, call=C.c_is_call(c))
        for k, v in bs.items():
            if g[k] == 0.0:
                g[k] = v
    return g

def by_expiry(chain) -> dict[dt.date, list]:
    out: dict[dt.date, list] = {}
    for c in C.chain_contracts(chain):
        out.setdefault(C.c_expiry(c), []).append(c)
    return out

def atm_iv(contracts: list, S: float, today: dt.date) -> float | None:
    """Average of call and put IV at the strike nearest spot."""
    if not contracts:
        return None
    k = min({C.c_strike(c) for c in contracts}, key=lambda x: abs(x - S))
    ivs = [_contract_iv(c, S, today) for c in contracts if C.c_strike(c) == k]
    ivs = [v for v in ivs if v]
    return _mean(ivs) if ivs else None

def iv_at_delta(contracts: list, S: float, today: dt.date, delta: float) -> float | None:
    """IV of the OTM contract whose delta is closest to `delta` (e.g. -0.25 put)."""
    want_call = delta > 0
    best, err = None, 9.0
    for c in contracts:
        if C.c_is_call(c) != want_call:
            continue
        e = abs(contract_delta(c, S, today) - delta)
        if e < err:
            best, err = c, e
    return _contract_iv(best, S, today) if best is not None and err < 0.15 else None

def constant_maturity(points: list[tuple[int, float]], target_dte: int) -> float | None:
    """Interpolate IV at a fixed maturity in total-variance space."""
    pts = sorted((d, v) for d, v in points if d > 0 and v)
    if not pts:
        return None
    if target_dte <= pts[0][0]:
        return pts[0][1]
    if target_dte >= pts[-1][0]:
        return pts[-1][1]
    for (d1, v1), (d2, v2) in zip(pts, pts[1:]):
        if d1 <= target_dte <= d2:
            w1, w2 = v1 * v1 * d1, v2 * v2 * d2
            w = w1 + (w2 - w1) * (target_dte - d1) / (d2 - d1)
            return math.sqrt(max(w, 0) / target_dte)
    return None

def term_points(chain, S: float, today: dt.date, max_dte: int = 400) -> list[tuple[int, float]]:
    pts = []
    for exp, cs in by_expiry(chain).items():
        d = (exp - today).days
        if 0 < d <= max_dte:
            v = atm_iv(cs, S, today)
            if v:
                pts.append((d, v))
    return sorted(pts)

def surface_snapshot(chain, S: float, today: dt.date, dtes=(30, 60, 90)) -> dict:
    """ATM IV at constant maturities plus 25-delta skew at ~30d."""
    pts = term_points(chain, S, today)
    snap = {f"iv{d}": constant_maturity(pts, d) for d in dtes}
    exps = by_expiry(chain)
    if exps:
        e30 = min(exps, key=lambda e: abs((e - today).days - 30))
        cs = exps[e30]
        p25 = iv_at_delta(cs, S, today, -0.25)
        c25 = iv_at_delta(cs, S, today, 0.25)
        a = atm_iv(cs, S, today)
        snap["put25"], snap["call25"], snap["atm30"] = p25, c25, a
        snap["skew25"] = (p25 - c25) / a if (p25 and c25 and a) else None
    return snap

def event_variance(front_iv: float, front_dte: int, back_iv: float, back_dte: int) -> float | None:
    """Implied variance of a single event move from a term-structure kink.

    Model: total variance to expiry i = sigma_d^2 * t_i + E, one event before the
    front expiry, same diffusive vol sigma_d in both (standard sell-side
    approximation). Returns E (so the implied one-day move is sqrt(E)), or None
    if the curve shows no event premium.
    """
    if front_dte <= 0 or back_dte <= front_dte:
        return None
    t1, t2 = front_dte / 365.0, back_dte / 365.0
    sd2 = (back_iv ** 2 * t2 - front_iv ** 2 * t1) / (t2 - t1)
    if sd2 <= 0:
        return None
    E = front_iv ** 2 * t1 - sd2 * t1
    return E if E > 0 else None


def implied_correlation(index_iv: float, comp_ivs: Sequence[float], weights: Sequence[float]) -> float | None:
    """CBOE-style implied correlation from index and component ATM IVs."""
    w = [float(x) for x in weights]; s = [float(x) for x in comp_ivs]
    if len(w) < 2 or len(w) != len(s) or any(x <= 0 for x in s) or sum(w) <= 0:
        return None
    tot = sum(w)
    ws = [a / tot * b for a, b in zip(w, s)]
    sq = sum(x * x for x in ws)
    num = index_iv ** 2 - sq
    den = sum(ws) ** 2 - sq
    return float(num / den) if den > 0 else None

def realized_correlation(index_rets: Sequence[float], comp_rets: list[Sequence[float]], weights: Sequence[float]) -> float | None:
    n = min([len(index_rets)] + [len(r) for r in comp_rets])
    if n < 15:
        return None
    s_i = math.sqrt(_var(list(index_rets)[-n:]) * TRADING_DAYS)
    vols = [math.sqrt(_var(list(r)[-n:]) * TRADING_DAYS) for r in comp_rets]
    return implied_correlation(s_i, vols, weights)
