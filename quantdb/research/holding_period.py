"""Expected value of long-option trades by holding period.

Question this answers: if you only BUY options (calls, puts or straddles) on SPY and always
sell to close (never exercise), what is the expected return per trade for intraday, multi-day,
multi-week and monthly holds, net of Schwab fees and the bid/ask spread, and how risky is it
for a small ($5K) account?

Method
------
* Real daily SPY prices and real daily VIX / VIX9D (implied vol) drive the simulation, so the
  volatility risk premium (implied vol usually above realized vol) is in the data, not assumed.
* Option prices are MODELED with Black-Scholes from those implied vols (ATM IV = ``ATM_VIX_RATIO``
  x VIX, a term structure between VIX9D and VIX, and a put skew). Spreads and fills are modeled.
  Real historical option quotes (DoltHub, 2019+) can be used to check the model; see
  ``calibration_check`` in the report.
* Every trade is rescaled so SPY is at today's price when it opens, so fees and contract sizes are
  what a trade costs today (fees are a fixed $ per contract, so this matters).
* Signals use only data known at the signal time. Multi-day trades open at the close of the signal
  day; intraday trades open at the next open and close at that day's close.
* Parameters are chosen on the in-sample years only, then scored on later out-of-sample years.

Intraday caveat: with daily bars there is no intraday path. Intraday stops/targets are judged from
the day's high/low assuming the stop is hit first when both could have been (conservative), and the
0DTE implied vol is modeled. A true intraday test needs minute data (Databento, ThetaData).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- assumptions

# Calibrated against 479 real SPY end-of-day quotes (DoltHub, 28 dates 2019-2026, 11-100 DTE):
# with these values the model's median price error is within +-2% at the money and within
# about +-6% for 25-40 delta options (see calibrate.py and the report).
ATM_VIX_RATIO = 0.85      # SPY ATM IV is ~15% below VIX (VIX also prices the put skew)
SKEW = 1.4                # IV = ATM * (1 - SKEW * ln(K/S) / sqrt(T)): OTM puts richer, OTM calls cheaper
DIV_YIELD = 0.013         # SPY dividend yield
# 0DTE: implied vol for the rest of the session. Median of VIX1D/VIX9D at the open, 914 days
# 2023-2026 (Yahoo), is 0.65; there is no free intraday option history to check it further.
INTRADAY_IV_OVER_VIX9D = 0.65

# Per-underlying settings. VIX9D/VIX gives the short-end term structure for both (no 9-day VXN).
UNDERLYINGS = {
    "SPY": dict(vol_index="VIX", atm_ratio=0.85, skew=1.4, div=0.013, intraday=0.65),
    # QQQ: no free historical QQQ quotes (DoltHub has none). Its ATM and 0DTE ratios are set so that
    # QQQ options carry the same premium over later realized vol as the calibrated SPY model does
    # (2017-2026: 30-day 0.866x, intraday 0.846x). Skew is assumed equal to SPY's. Less certain.
    "QQQ": dict(vol_index="VXN", atm_ratio=0.87, skew=1.4, div=0.006, intraday=0.69),
}


def use_underlying(symbol: str):
    """Point the pricing globals at one underlying's calibrated settings."""
    global ATM_VIX_RATIO, SKEW, DIV_YIELD, INTRADAY_IV_OVER_VIX9D
    u = UNDERLYINGS[symbol]
    ATM_VIX_RATIO, SKEW, DIV_YIELD, INTRADAY_IV_OVER_VIX9D = u["atm_ratio"], u["skew"], u["div"], u["intraday"]
STRIKE_STEP = 1.0         # SPY strikes are $1 apart near the money
MIN_TICK = 0.01
ENTRY_MARKUP = 0.0        # stress test: pay this much more than the model price when opening
FILL = 1.0               # share of the half-spread paid on each fill (1 = buy at ask, sell at bid)

# Schwab / thinkorswim, Dec 2026: $0.65 per contract each way, plus pass-through reg fees.
COMMISSION = 0.65
ORF = 0.002               # per contract, buys and sells
FINRA_TAF = 0.00279       # per contract, sells
SEC_PER_DOLLAR = 20.60e-6  # on sale proceeds


def half_spread(mid: float, dte_cal: float) -> float:
    """Half of the bid/ask spread for a SPY option. Matches the median real SPY spread on DoltHub
    2019-2026 ($0.03 at 11-25 DTE, $0.05 at 26-100 DTE, about 0.5-0.8% of the mid)."""
    full = 0.01 + 0.004 * mid + (0.01 if dte_cal > 20 else 0.0)
    full = min(max(full, 0.01), 0.25)
    return full / 2


def open_fee(contracts: int) -> float:
    return contracts * (COMMISSION + ORF)


def close_fee(contracts: int, price: float) -> float:
    if price <= 0:
        return 0.0  # expired worthless, no closing trade
    return contracts * (COMMISSION + ORF + FINRA_TAF) + contracts * price * 100 * SEC_PER_DOLLAR


# ----------------------------------------------------------------------------- pricing

def _ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs(s, k, t, r, q, vol, call):
    if t <= 1e-9 or vol <= 0:
        return max(s - k, 0.0) if call else max(k - s, 0.0)
    vt = vol * math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * vol * vol) * t) / vt
    d2 = d1 - vt
    if call:
        return s * math.exp(-q * t) * _ncdf(d1) - k * math.exp(-r * t) * _ncdf(d2)
    return k * math.exp(-r * t) * _ncdf(-d2) - s * math.exp(-q * t) * _ncdf(-d1)


def bs_delta(s, k, t, r, q, vol, call):
    if t <= 1e-9:
        return (1.0 if s > k else 0.0) if call else (-1.0 if s < k else 0.0)
    vt = vol * math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * vol * vol) * t) / vt
    return math.exp(-q * t) * (_ncdf(d1) if call else _ncdf(d1) - 1)


def skewed_iv(atm: float, s: float, k: float, t: float) -> float:
    t = max(t, 1 / 365)
    return float(np.clip(atm * (1 - SKEW * math.log(k / s) / math.sqrt(t)), 0.4 * atm, 3 * atm))


def atm_iv(row, dte_cal: float) -> float:
    """ATM implied vol for a tenor, interpolated in variance between VIX9D (9d) and VIX (30d)."""
    v30 = row["vix"] / 100 * ATM_VIX_RATIO
    v9 = row["vix9d"] / 100 * ATM_VIX_RATIO
    if dte_cal <= 9:
        return v9
    if dte_cal >= 30:
        return v30  # flat beyond 30d (VIX3M not used)
    w = (dte_cal - 9) / 21
    return math.sqrt(max((1 - w) * v9 ** 2 * 9 + w * v30 ** 2 * 30, 1e-8) / dte_cal)


def pick_strike(s, t, r, vol_atm, target_delta, call):
    """Strike on the $1 grid whose delta is closest to target (abs value)."""
    best, best_err = None, 9
    centre = round(s / STRIKE_STEP) * STRIKE_STEP
    for i in range(-80, 81):
        k = centre + i * STRIKE_STEP
        if k <= 0:
            continue
        d = abs(bs_delta(s, k, t, r, DIV_YIELD, skewed_iv(vol_atm, s, k, t), call))
        err = abs(d - target_delta)
        if err < best_err:
            best, best_err = k, err
    return best


# ----------------------------------------------------------------------------- data

def load_market(folder: str | Path, symbol: str = "SPY") -> pd.DataFrame:
    folder = Path(folder)

    def rd(name):
        df = pd.read_csv(folder / f"{name}.csv", parse_dates=["date"]).set_index("date").sort_index()
        df.columns = [c.lower() for c in df.columns]
        return df[~df.index.duplicated()]

    spy = rd(symbol)
    vix = rd(UNDERLYINGS.get(symbol, UNDERLYINGS["SPY"])["vol_index"])
    df = spy[["open", "high", "low", "close"]].copy()
    df["vix_open"] = vix["open"].reindex(df.index)
    df["vix"] = vix["close"].reindex(df.index)  # the underlying's 30-day vol index (VIX or VXN)
    spx_vix = rd("VIX")["close"].reindex(df.index)
    try:
        v9 = rd("VIX9D")["close"].reindex(df.index)
    except FileNotFoundError:
        v9 = pd.Series(np.nan, index=df.index)
    # before VIX9D exists (2011): scale VIX by the median VIX9D/VIX ratio at the same VIX level bucket
    ratio = (v9 / spx_vix)
    med = float(ratio.dropna().median()) if ratio.notna().any() else 0.95
    df["vix9d"] = df["vix"] * ratio.fillna(med)  # 9-day vol = 30-day index x the S&P 9d/30d ratio
    try:
        irx = rd("IRX")["close"].reindex(df.index).ffill()
        df["rate"] = (irx / 100).fillna(0.02)
    except FileNotFoundError:
        df["rate"] = 0.02
    df = df.dropna(subset=["open", "close", "vix"])
    lr = np.log(df["close"]).diff()
    df["rv10"] = lr.rolling(10).std() * math.sqrt(252)
    df["rv20"] = lr.rolling(20).std() * math.sqrt(252)
    df["sma50"] = df["close"].rolling(50).mean()
    d = df["close"].diff()
    up = d.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean()
    df["rsi2"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return df.dropna(subset=["sma50", "rv20"])


# ----------------------------------------------------------------------------- strategies

SIGNALS = {
    "always_call": "Buy a call every time (bets on the market's upward drift)",
    "always_put": "Buy a put every time (hedge-style bet on declines)",
    "trend": "Call if SPY is above its 50-day average, else put",
    "mean_reversion": "Call after a sharp drop (RSI(2) < 10), put after a sharp rise (RSI(2) > 90), else no trade",
    "straddle": "Buy an ATM call and put together (bet on a big move either way)",
    "straddle_cheap_vol": "Straddle only when implied vol is below the last 20 days' realized vol",
}


def signal(row, name) -> str | None:
    """Returns 'call', 'put', 'straddle' or None, from data known at that row's close."""
    if name == "always_call":
        return "call"
    if name == "always_put":
        return "put"
    if name == "trend":
        return "call" if row["close"] > row["sma50"] else "put"
    if name == "mean_reversion":
        if row["rsi2"] < 10:
            return "call"
        if row["rsi2"] > 90:
            return "put"
        return None
    if name == "straddle":
        return "straddle"
    if name == "straddle_cheap_vol":
        return "straddle" if row["vix"] / 100 * ATM_VIX_RATIO < row["rv20"] else None
    raise KeyError(name)


@dataclass(frozen=True)
class Config:
    horizon: str
    signal: str
    dte: int            # calendar days to expiry at entry (0 = same-day expiry)
    hold: int           # trading days held (0 = intraday)
    delta: float        # target |delta| of each leg (straddle: ATM)
    take_profit: float | None = None  # e.g. 0.5 = close at +50%
    stop: float | None = None         # e.g. -0.5 = close at -50%

    @property
    def key(self):
        tp = f"tp{int(self.take_profit*100)}" if self.take_profit else "notp"
        sl = f"sl{int(-self.stop*100)}" if self.stop else "nosl"
        return f"{self.horizon}|{self.signal}|{self.dte}d|hold{self.hold}|d{self.delta}|{tp}|{sl}"


HORIZONS = {
    "intraday": dict(dte=[0], hold=[0], delta=[0.5, 0.3], exits=[(None, None), (0.5, -0.5), (1.0, -0.5)]),
    "multi_day": dict(dte=[7, 14], hold=[1, 3, 5], delta=[0.5, 0.3], exits=[(None, None), (0.5, -0.5)]),
    "multi_week": dict(dte=[30, 45], hold=[10, 15], delta=[0.5, 0.3], exits=[(None, None), (0.5, -0.5)]),
    "monthly": dict(dte=[45, 60, 90], hold=[21], delta=[0.5, 0.3], exits=[(None, None), (1.0, -0.5)]),
}


def all_configs() -> list[Config]:
    out = []
    for h, g in HORIZONS.items():
        for sig, dte, hold, delta, (tp, sl) in itertools.product(SIGNALS, g["dte"], g["hold"], g["delta"], g["exits"]):
            if sig.startswith("straddle") and delta != 0.5:
                continue
            if dte and hold * 7 / 5 >= dte:
                continue
            out.append(Config(h, sig, dte, hold, delta, tp, sl))
    return out


# ----------------------------------------------------------------------------- trade simulation

@dataclass
class Trade:
    entry: str
    exit: str
    kind: str
    entry_cost: float   # $ per "unit" (1 contract, or 1 call + 1 put), incl. spread, excl. fees
    pnl: float          # $ per unit, net of fees and spread
    ret: float          # pnl / (entry_cost + open fees)
    days: int


def _legs(kind):
    return [True] if kind == "call" else [False] if kind == "put" else [True, False]


def simulate(df: pd.DataFrame, cfg: Config, s_now: float, intraday_share: float) -> list[Trade]:
    rows = df.to_dict("records")
    dates = df.index
    trades: list[Trade] = []
    i = 1
    n = len(rows)
    while i < n - max(cfg.hold, 1) - 1:
        sig_row = rows[i]
        kind = signal(sig_row, cfg.signal)
        if kind is None:
            i += 1
            continue
        if cfg.hold == 0:
            t = _intraday(rows[i + 1], cfg, kind, s_now, intraday_share)
            if t:
                t.entry = t.exit = str(dates[i + 1].date())
                trades.append(t)
            i += 1  # can trade again the next day
            continue
        t, used = _swing(rows, i, cfg, kind, s_now)
        t.entry, t.exit = str(dates[i].date()), str(dates[i + used].date())
        trades.append(t)
        i += max(used, 1)
    return trades


def _legs_setup(s, t, r, row, cfg, kind):
    vol = atm_iv(row, max(cfg.dte, 1))
    legs = []
    for call in _legs(kind):
        delta = 0.5 if kind == "straddle" else cfg.delta
        k = pick_strike(s, t, r, vol, delta, call)
        legs.append((call, k))
    return legs


def _value(s, legs, t, r, vol_atm):
    mids = [bs(s, k, t, r, DIV_YIELD, skewed_iv(vol_atm, s, k, t), c) for c, k in legs]
    return mids


def _swing(rows, i, cfg: Config, kind, s_now):
    row = rows[i]
    scale = s_now / row["close"]
    s0 = s_now
    t0 = cfg.dte / 365
    r = row["rate"]
    legs = _legs_setup(s0, t0, r, row, cfg, kind)
    mids = _value(s0, legs, t0, r, atm_iv(row, cfg.dte))
    buy = [round(m * (1 + ENTRY_MARKUP) + FILL * half_spread(m, cfg.dte), 2) for m in mids]
    cost = sum(buy) * 100
    fees_open = open_fee(len(legs))
    basis = cost + fees_open
    used = cfg.hold
    exit_val = None
    for j in range(1, cfg.hold + 1):
        rj = rows[i + j]
        dte_left = cfg.dte - j * 7 / 5
        tj = max(dte_left, 0) / 365
        sj = rj["close"] * scale
        mids = _value(sj, legs, tj, rj["rate"], atm_iv(rj, max(dte_left, 1)))
        sell = [max(m - FILL * half_spread(m, dte_left), 0.0) for m in mids]
        sell = [0.0 if m < 0.005 else max(round(x, 2), 0.0) for m, x in zip(mids, sell)]
        val = sum(sell) * 100 - sum(close_fee(1, x) for x in sell)
        ret = (val - basis) / basis
        if j == cfg.hold or (cfg.take_profit and ret >= cfg.take_profit) or (cfg.stop and ret <= cfg.stop):
            exit_val, used = val, j
            break
    pnl = exit_val - basis
    return Trade("", "", kind, cost, pnl, pnl / basis, used), used


def _intraday(row, cfg: Config, kind, s_now, share):
    """0DTE: buy at the open, sell by the close (or at a target/stop judged from high/low)."""
    scale = s_now / row["open"]
    s0 = s_now
    session = 1 / 252
    r = row["rate"]
    vix_open = row.get("vix_open") or row["vix"]
    vol = vix_open / row["vix"] * row["vix9d"] / 100 * INTRADAY_IV_OVER_VIX9D
    legs = []
    for call in _legs(kind):
        delta = 0.5 if kind == "straddle" else cfg.delta
        legs.append((call, pick_strike(s0, session, r, vol, delta, call)))
    mids = [bs(s0, k, session, r, 0, skewed_iv(vol, s0, k, session), c) for c, k in legs]
    if min(mids) < 0.03:
        return None
    buy = [round(m * (1 + ENTRY_MARKUP) + FILL * half_spread(m, 0), 2) for m in mids]
    cost = sum(buy) * 100
    basis = cost + open_fee(len(legs))

    def value_at(s, t_left):
        ms = [bs(s, k, t_left, r, 0, skewed_iv(vol, s, k, max(t_left, 1e-6)), c) for c, k in legs]
        sell = [0.0 if m < 0.005 else max(round(m - FILL * half_spread(m, 0), 2), 0.0) for m in ms]
        return sum(sell) * 100 - sum(close_fee(1, x) for x in sell)

    hi, lo, cl = row["high"] * scale, row["low"] * scale, row["close"] * scale
    # value at the session extremes, priced mid-session (half the day left)
    v_hi, v_lo = value_at(hi, session / 2), value_at(lo, session / 2)
    worst, best = min(v_hi, v_lo), max(v_hi, v_lo)
    if cfg.stop and (worst - basis) / basis <= cfg.stop:
        val = basis * (1 + cfg.stop)  # stop assumed hit first (conservative)
    elif cfg.take_profit and (best - basis) / basis >= cfg.take_profit:
        val = basis * (1 + cfg.take_profit)
    else:
        val = value_at(cl, 10 / (60 * 6.5) / 252)  # sold ~10 minutes before the close
    pnl = val - basis
    return Trade("", "", kind, cost, pnl, pnl / basis, 0)


# ----------------------------------------------------------------------------- statistics

def boot_ci(x: np.ndarray, stat=np.mean, n=4000, seed=0, alpha=0.05):
    if len(x) < 5:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    s = stat(x[idx], axis=1)
    return float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))


def kelly_fraction(r: np.ndarray) -> float:
    """Fraction of equity to put into premium that maximizes E[log growth] (0 if EV <= 0)."""
    if len(r) == 0 or r.mean() <= 0:
        return 0.0
    fs = np.linspace(0, 1, 201)[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        g = [np.mean(np.log(np.maximum(1 + f * r, 1e-12))) for f in fs]
    best = int(np.argmax(g))
    return float(fs[best]) if g[best] > 0 else 0.0


def summarize(trades: list[Trade], years: float) -> dict:
    if not trades:
        return {"n": 0}
    r = np.array([t.ret for t in trades])
    pnl = np.array([t.pnl for t in trades])
    wins, losses = r[r > 0], r[r <= 0]
    lo, hi = boot_ci(r)
    se = r.std(ddof=1) / math.sqrt(len(r)) if len(r) > 1 else float("nan")
    return {
        "n": len(r),
        "trades_per_year": len(r) / years,
        "win_rate": float((r > 0).mean()),
        "mean_ret": float(r.mean()),
        "mean_ret_ci95": [lo, hi],
        "t_stat": float(r.mean() / se) if se and se > 0 else float("nan"),
        "median_ret": float(np.median(r)),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "std_ret": float(r.std(ddof=1)) if len(r) > 1 else 0.0,
        "pctl": {p: float(np.percentile(r, p)) for p in (5, 25, 50, 75, 95)},
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf"),
        "mean_cost": float(np.mean([t.entry_cost for t in trades])),
        "mean_pnl_per_unit": float(pnl.mean()),
        "kelly": kelly_fraction(r),
        "total_loss_rate": float((r <= -0.95).mean()),
        "hist": np.histogram(np.clip(r, -1, 3), bins=np.linspace(-1, 3, 41))[0].tolist(),
    }


def account_sim(trades: list[Trade], frac: float, start=5000.0, unit_cost=None, n_paths=5000,
                horizon_trades=None, seed=1, min_one_cap: float | None = None) -> dict:
    """Monte Carlo of a $5K account. Each trade buys floor(frac*equity/unit_cost) units; if that is 0
    the trade is skipped, unless ``min_one_cap`` is set: then one unit is bought whenever it costs at
    most min_one_cap x equity (the "at least one contract" rule a small account needs). Trades are
    resampled from the out-of-sample history; one path = one year of trades."""
    r = np.array([t.ret for t in trades])
    if len(r) == 0:
        return {}
    unit_cost = unit_cost or float(np.median([t.entry_cost + open_fee(1 if t.kind != 'straddle' else 2) for t in trades]))
    m = int(horizon_trades or len(r))
    rng = np.random.default_rng(seed)
    draws = r[rng.integers(0, len(r), size=(n_paths, m))]
    eq = np.full(n_paths, start)
    peak = eq.copy()
    mdd = np.zeros(n_paths)
    skipped = np.zeros(n_paths)
    for j in range(m):
        units = np.floor(frac * eq / unit_cost)
        if min_one_cap:
            units = np.where((units == 0) & (unit_cost <= min_one_cap * eq), 1, units)
        skipped += units == 0
        eq = eq + units * unit_cost * draws[:, j]
        peak = np.maximum(peak, eq)
        mdd = np.maximum(mdd, 1 - eq / peak)
    return {
        "frac": frac,
        "unit_cost": unit_cost,
        "trades": m,
        "median_end": float(np.median(eq)),
        "mean_end": float(eq.mean()),
        "p5_end": float(np.percentile(eq, 5)),
        "p95_end": float(np.percentile(eq, 95)),
        "p_loss": float((eq < start).mean()),
        "p_dd50": float((mdd >= 0.5).mean()),
        "p_ruin": float((eq < unit_cost).mean()),  # can no longer afford one unit
        "median_mdd": float(np.median(mdd)),
        "skipped_share": float(skipped.mean() / m),
    }


def history_path(trades: list[Trade], frac: float, start=5000.0, unit_cost=None, min_one_cap=None) -> dict:
    """The actual out-of-sample sequence of trades, once, with the same sizing rule."""
    unit_cost = unit_cost or float(np.median([t.entry_cost for t in trades]))
    eq, peak, mdd, curve = start, start, 0.0, []
    for t in trades:
        units = math.floor(frac * eq / unit_cost)
        if min_one_cap and units == 0 and unit_cost <= min_one_cap * eq:
            units = 1
        eq += units * unit_cost * t.ret
        peak = max(peak, eq)
        mdd = max(mdd, 1 - eq / peak)
        curve.append((t.exit, round(eq, 2)))
    return {"end": eq, "max_drawdown": mdd, "curve": curve[:: max(1, len(curve) // 150)]}


# ----------------------------------------------------------------------------- position sizing math

def growth_rate(r: np.ndarray, f: float) -> float:
    """Expected log growth per trade, g(f) = E[ln(1 + f*r)], when a fraction f of equity buys premium
    and r is the trade's return on that premium (r >= -1: a long option can lose at most its premium)."""
    return float(np.mean(np.log(np.maximum(1 + f * r, 1e-12))))


def sizing(r: np.ndarray, trades_per_year: float, unit_cost: float, start=5000.0, n_boot=400, seed=5) -> dict:
    """Position-size math for one strategy.

    * Kelly fraction f* = argmax_f E[ln(1+f r)] on the out-of-sample trade returns.
    * Estimation risk: the same Kelly is recomputed on bootstrap resamples of the trades, giving a
      distribution of f*. Overbetting (f > true f*) hurts far more than underbetting, so the
      recommended size is the smaller of half-Kelly and the 25th percentile of bootstrap Kelly.
    * If the 95% interval of the mean return includes zero the edge is not proven: the recommended
      real-money size is 0 (paper trade), and half-Kelly is shown for reference only.
    """
    r = np.asarray(r)
    k_point = kelly_fraction(r)
    rng = np.random.default_rng(seed)
    boots = np.array([kelly_fraction(r[rng.integers(0, len(r), len(r))]) for _ in range(n_boot)])
    means = np.array([r[rng.integers(0, len(r), len(r))].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(means, [0.025, 0.975])
    proven = lo > 0
    f_rec = min(0.5 * k_point, float(np.quantile(boots, 0.25))) if proven else 0.0
    f_ref = 0.5 * k_point
    out = {
        "kelly": k_point,
        "kelly_boot_p25": float(np.quantile(boots, 0.25)),
        "kelly_boot_p50": float(np.quantile(boots, 0.5)),
        "kelly_boot_p75": float(np.quantile(boots, 0.75)),
        "p_mean_positive": float((means > 0).mean()),
        "edge_proven": bool(proven),
        "recommended_fraction": f_rec,
        "half_kelly_fraction": f_ref,
        "min_fraction_for_one_contract": unit_cost / start,
        "unit_cost": unit_cost,
    }
    for name, f in (("recommended", f_rec), ("half_kelly", f_ref)):
        g = growth_rate(r, f)
        out[name] = {
            "fraction": f,
            "risk_per_trade": f * start,               # max loss = premium paid
            "contracts_at_5k": math.floor(f * start / unit_cost) if unit_cost else 0,
            "ev_per_trade_usd": f * start * float(r.mean()),
            "growth_per_trade": g,
            "median_growth_per_year": math.exp(g * trades_per_year) - 1 if f else 0.0,
        }
    return out


def per_year(trades: list[Trade]) -> dict:
    by = {}
    for t in trades:
        by.setdefault(t.entry[:4], []).append(t.ret)
    return {y: {"n": len(v), "mean_ret": float(np.mean(v))} for y, v in sorted(by.items())}


# ----------------------------------------------------------------------------- study

_POOL_STATE = {}


def _init_pool(is_df, oos_df, s_now, share, is_start, oos_first):
    _POOL_STATE.update(is_df=is_df, oos_df=oos_df, s_now=s_now, share=share, is_start=is_start, oos_first=oos_first)


def _run_cfg(cfg):
    st = _POOL_STATE
    ti = [t for t in simulate(st["is_df"], cfg, st["s_now"], st["share"]) if t.entry >= st["is_start"]]
    to = [t for t in simulate(st["oos_df"], cfg, st["s_now"], st["share"]) if t.entry >= st["oos_first"]]
    return cfg, ti, to


@dataclass
class Study:
    data_folder: str
    symbol: str = "SPY"
    is_start: str = "2017-03-01"
    is_end: str = "2021-12-31"
    oos_start: str = "2022-01-01"
    oos_end: str | None = None
    min_is_trades: int = 30
    workers: int = 4
    results: dict = field(default_factory=dict)

    def run(self, configs=None, progress=True):
        global FILL, ATM_VIX_RATIO, ENTRY_MARKUP
        use_underlying(self.symbol)
        df = load_market(self.data_folder, self.symbol)
        s_now = float(df["close"].iloc[-1])
        is_df = df[(df.index >= pd.Timestamp(self.is_start) - pd.Timedelta(days=10)) & (df.index <= self.is_end)]
        oos_df = df[df.index >= pd.Timestamp(self.oos_start) - pd.Timedelta(days=10)]
        if self.oos_end:
            oos_df = oos_df[oos_df.index <= self.oos_end]
        oos_first = str(df.index[df.index >= self.oos_start][0].date())
        # share of daily variance that happens during the session (estimated on the in-sample years only)
        oc = np.log(is_df["close"] / is_df["open"])
        cc = np.log(is_df["close"]).diff()
        share = float((oc ** 2).mean() / (cc ** 2).mean())
        years_is = (is_df.index[-1] - pd.Timestamp(self.is_start)).days / 365.25
        years_oos = (oos_df.index[-1] - pd.Timestamp(self.oos_start)).days / 365.25
        configs = configs or all_configs()
        from multiprocessing import Pool
        args = (is_df, oos_df, s_now, share, self.is_start, oos_first)
        with Pool(self.workers, initializer=_init_pool, initargs=args) as pool:
            done = pool.map(_run_cfg, configs, chunksize=4)
        rows = {}
        for cfg, ti, to in done:
            rows[cfg.key] = {"config": asdict(cfg), "is": summarize(ti, years_is), "oos": summarize(to, years_oos),
                             "_oos_trades": to}
        best = {}
        _init_pool(*args)
        for h in HORIZONS:
            # model choice: best in-sample mean return per trade (with enough trades), judged out of sample
            cands = [(k, v) for k, v in rows.items() if v["config"]["horizon"] == h
                     and v["is"].get("n", 0) >= self.min_is_trades]
            k, v = max(cands, key=lambda kv: kv[1]["is"]["mean_ret"])
            to = v["_oos_trades"]
            if not to:
                best[h] = {"key": k, "config": v["config"], "is": v["is"], "oos": v["oos"]}
                continue
            r = np.array([t.ret for t in to])
            ucost = float(np.median([t.entry_cost + open_fee(2 if t.kind == "straddle" else 1) for t in to]))
            tpy = v["oos"]["trades_per_year"]
            sz = sizing(r, tpy, ucost)
            f_sim = sz["recommended_fraction"] or sz["half_kelly_fraction"] or 0.10
            fracs = sorted({round(f_sim, 4), 0.10, 0.25})
            sims = {f"{f:.4f}": account_sim(to, f, unit_cost=ucost, horizon_trades=int(round(tpy))) for f in fracs}
            # what a $5K account can actually do: at least one contract while it costs <= 15% of equity
            sims["one_min"] = account_sim(to, f_sim, unit_cost=ucost, horizon_trades=int(round(tpy)), min_one_cap=0.15)
            # robustness of the chosen setup: fills at mid+1/2 half-spread, and options 5% richer
            cfg = Config(**v["config"])
            sens = {}
            for label, fill, ratio, mk in (("fill_half_spread", 0.5, ATM_VIX_RATIO, 0.0),
                                           ("iv_plus_5pct", FILL, ATM_VIX_RATIO * 1.05, 0.0),
                                           ("entry_5pct_over_model", FILL, ATM_VIX_RATIO, 0.05),
                                           ("entry_10pct_over_model", FILL, ATM_VIX_RATIO, 0.10)):
                old = (FILL, ATM_VIX_RATIO, ENTRY_MARKUP)
                FILL, ATM_VIX_RATIO, ENTRY_MARKUP = fill, ratio, mk
                try:
                    tt = [t for t in simulate(oos_df, cfg, s_now, share) if t.entry >= oos_first]
                finally:
                    FILL, ATM_VIX_RATIO, ENTRY_MARKUP = old
                sens[label] = summarize(tt, years_oos)
                sens[label].pop("hist", None)
            best[h] = {"key": k, "config": v["config"], "is": v["is"], "oos": v["oos"], "sizing": sz, "sims": sims,
                       "history": {f"{f:.4f}": history_path(to, f, unit_cost=ucost) for f in fracs}
                                  | {"one_min": history_path(to, f_sim, unit_cost=ucost, min_one_cap=0.15)},
                       "trades": [[t.entry, round(t.ret, 4)] for t in to],
                       "per_year": per_year(to), "sensitivity": sens,
                       "n_configs_tested": len(cands),
                       "share_positive_oos": float(np.mean([c[1]["oos"].get("mean_ret", -1) > 0 for c in cands])),
                       "best_oos_in_horizon": max(((c[0], c[1]["oos"].get("mean_ret", -9)) for c in cands
                                                   if c[1]["oos"].get("n", 0) >= 20), key=lambda x: x[1])}
            if progress:
                o = v["oos"]
                print(f"{h:11s} {k:58s} OOS n={o['n']} mean={o['mean_ret']:+.3f} win={o['win_rate']:.2f} "
                      f"ci=[{o['mean_ret_ci95'][0]:+.3f},{o['mean_ret_ci95'][1]:+.3f}] kelly={sz['kelly']:.3f}", flush=True)
        self.results = {
            "meta": {"symbol": self.symbol, "data_start": str(df.index[0].date()), "data_end": str(df.index[-1].date()),
                     "is": [self.is_start, str(is_df.index[-1].date())],
                     "oos": [self.oos_start, str(oos_df.index[-1].date())],
                     "spy_now": s_now, "intraday_variance_share": share,
                     "assumptions": {"atm_vix_ratio": ATM_VIX_RATIO, "skew": SKEW, "div_yield": DIV_YIELD,
                                     "fill": FILL, "commission": COMMISSION, "orf": ORF, "finra_taf": FINRA_TAF,
                                     "sec_per_dollar": SEC_PER_DOLLAR}},
            "signals": SIGNALS,
            "best": best,
            "all": {k: {kk: vv for kk, vv in v.items() if kk != "_oos_trades"} for k, v in rows.items()},
        }
        return self.results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data", help="folder with SPY.csv, VIX.csv, VIX9D.csv, IRX.csv")
    ap.add_argument("--out", default="holding_period_results.json")
    ap.add_argument("--is-start", default="2017-03-01")
    ap.add_argument("--is-end", default="2021-12-31")
    ap.add_argument("--oos-start", default="2022-01-01")
    ap.add_argument("--oos-end", default=None)
    ap.add_argument("--symbol", default="SPY", choices=sorted(UNDERLYINGS))
    ap.add_argument("--swap", action="store_true",
                    help="second fold: choose on the later years, test on the earlier ones")
    a = ap.parse_args(argv)
    if a.swap:
        st = Study(a.data, a.symbol, is_start=a.oos_start, is_end="2099-12-31", oos_start=a.is_start, oos_end=a.is_end)
    else:
        st = Study(a.data, a.symbol, is_start=a.is_start, is_end=a.is_end, oos_start=a.oos_start, oos_end=a.oos_end)
    res = st.run()
    Path(a.out).write_text(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
