"""Backtest results: statistics, JSON export and a self-contained HTML report."""
from __future__ import annotations

import html
import json
import math
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from .instruments import OptionContract

if TYPE_CHECKING:
    from .algorithm import Algorithm
    from .orders import Order
    from .portfolio import Trade

TRADING_DAYS = 252


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def compute_stats(times: list[datetime], equity: list[float], trades: list["Trade"], fees: float,
                  benchmark: list[float | None] | None = None, rf: float = 0.0) -> dict:
    if not equity:
        return {}
    start, end = equity[0], equity[-1]
    rets = [b / a - 1 for a, b in zip(equity, equity[1:]) if a > 0]
    years = max((times[-1] - times[0]).days / 365.25, 1 / 365.25)
    total = end / start - 1 if start else 0.0
    cagr = (end / start) ** (1 / years) - 1 if start > 0 and end > 0 else -1.0
    daily_rf = rf / TRADING_DAYS
    excess = [r - daily_rf for r in rets]
    vol = _std(rets) * math.sqrt(TRADING_DAYS)
    sd = _std(excess)
    sharpe = (sum(excess) / len(excess)) / sd * math.sqrt(TRADING_DAYS) if sd > 0 else 0.0
    downside = [min(r, 0.0) for r in excess]
    dd_dev = math.sqrt(sum(d * d for d in downside) / len(downside)) if downside else 0.0
    sortino = (sum(excess) / len(excess)) / dd_dev * math.sqrt(TRADING_DAYS) if dd_dev > 0 else 0.0
    peak, max_dd, dd_days, cur_dd_start, longest = equity[0], 0.0, 0, None, 0
    for t, v in zip(times, equity):
        if v >= peak:
            peak = v
            if cur_dd_start is not None:
                longest = max(longest, (t - cur_dd_start).days)
            cur_dd_start = None
        else:
            cur_dd_start = cur_dd_start or t
            max_dd = min(max_dd, v / peak - 1)
    if cur_dd_start is not None:
        longest = max(longest, (times[-1] - cur_dd_start).days)
    wins = [t.pnl for t in trades if t.pnl > 0]
    losses = [t.pnl for t in trades if t.pnl <= 0]
    gross_win, gross_loss = sum(wins), -sum(losses)
    bench_ret = None
    beta = alpha = None
    if benchmark and benchmark[0] and benchmark[-1]:
        bench_ret = benchmark[-1] / benchmark[0] - 1
        b_rets = [b / a - 1 for a, b in zip(benchmark, benchmark[1:]) if a and b]
        if len(b_rets) == len(rets) and len(rets) > 2:
            mb, mr = sum(b_rets) / len(b_rets), sum(rets) / len(rets)
            cov = sum((x - mr) * (y - mb) for x, y in zip(rets, b_rets)) / (len(rets) - 1)
            var = _std(b_rets) ** 2
            if var > 0:
                beta = cov / var
                alpha = (mr - daily_rf - beta * (mb - daily_rf)) * TRADING_DAYS
    return {
        "start_equity": round(start, 2),
        "final_equity": round(end, 2),
        "total_return": total,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": cagr / abs(max_dd) if max_dd < 0 else 0.0,
        "longest_drawdown_days": longest,
        "trades": len(trades),
        "win_rate": len(wins) / len(trades) if trades else 0.0,
        "avg_win": gross_win / len(wins) if wins else 0.0,
        "avg_loss": -gross_loss / len(losses) if losses else 0.0,
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else (math.inf if gross_win > 0 else 0.0),
        "expectancy": sum(t.pnl for t in trades) / len(trades) if trades else 0.0,
        "fees": round(fees, 2),
        "benchmark_return": bench_ret,
        "alpha": alpha,
        "beta": beta,
    }


def _sym(s) -> str:
    return s.symbol.replace(" ", "") if isinstance(s, OptionContract) else str(s)


def _json_safe(v):
    if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
        return None
    return v


class BacktestResult:
    def __init__(self, algo: "Algorithm", equity_curve, greeks_curve, orders: list["Order"], trades: list["Trade"],
                 logs: list[dict], charts: dict, runtime: float = 0.0):
        self.algorithm_name = type(algo).__name__
        self.times = [e[0] for e in equity_curve]
        self.equity = [e[1] for e in equity_curve]
        self.cash = [e[2] for e in equity_curve]
        self.benchmark = [e[3] for e in equity_curve]
        self.greeks = greeks_curve
        self.orders = orders
        self.trades = trades
        self.logs = logs
        self.charts = charts
        self.runtime = runtime
        self.open_positions = [
            {"symbol": _sym(p.symbol), "quantity": p.quantity, "avg_price": round(p.avg_price, 4),
             "mark": round(algo.portfolio.marks.get(p.symbol, p.avg_price), 4)}
            for p in algo.portfolio.positions.values()]
        self.stats = compute_stats(self.times, self.equity, trades, algo.portfolio.total_fees,
                                   self.benchmark, algo.risk_free_rate)

    # ------------------------------------------------------------------ export
    def drawdown(self) -> list[float]:
        peak, out = -math.inf, []
        for v in self.equity:
            peak = max(peak, v)
            out.append(v / peak - 1 if peak > 0 else 0.0)
        return out

    def to_dict(self) -> dict:
        dd = self.drawdown()
        return {
            "algorithm": self.algorithm_name,
            "runtime_seconds": round(self.runtime, 3),
            "stats": {k: _json_safe(v) for k, v in self.stats.items()},
            "equity": [{"t": t.isoformat(), "equity": round(e, 2), "cash": round(c, 2),
                        "benchmark": round(b, 2) if b else None, "drawdown": round(d, 6)}
                       for t, e, c, b, d in zip(self.times, self.equity, self.cash, self.benchmark, dd)],
            "greeks": [{"t": t.isoformat(), "delta": round(d, 4), "gamma": round(g, 6), "theta": round(th, 4),
                        "vega": round(v, 4)} for t, d, g, th, v in self.greeks],
            "trades": [t.to_dict() for t in self.trades],
            "orders": [{
                "id": o.id, "time": o.time.isoformat() if o.time else None, "type": o.type.value,
                "status": o.status.value, "quantity": o.quantity, "limit_price": o.limit_price, "tag": o.tag,
                "message": o.message, "fee": round(o.fee, 2),
                "legs": [{"symbol": _sym(f.symbol), "quantity": f.quantity, "price": round(f.price, 4)} for f in o.fills]
                or [{"symbol": _sym(l.symbol), "quantity": l.quantity * o.quantity, "price": None} for l in o.legs],
            } for o in self.orders],
            "open_positions": self.open_positions,
            "charts": {c: {s: [{"t": t, "value": v} for t, v in pts] for s, pts in series.items()}
                       for c, series in self.charts.items()},
            "logs": self.logs,
        }

    def to_json(self, path: str | Path | None = None) -> str:
        text = json.dumps(self.to_dict(), indent=2)
        if path:
            Path(path).write_text(text)
        return text

    def summary(self) -> str:
        s = self.stats
        pct = lambda v: "n/a" if v is None else f"{v * 100:,.2f}%"
        num = lambda v: "n/a" if v is None else f"{v:,.2f}"
        lines = [
            f"{self.algorithm_name}: {self.times[0]:%Y-%m-%d} -> {self.times[-1]:%Y-%m-%d}",
            f"  Final equity     {num(s['final_equity'])}",
            f"  Total return     {pct(s['total_return'])}   (benchmark {pct(s['benchmark_return'])})",
            f"  CAGR             {pct(s['cagr'])}",
            f"  Sharpe / Sortino {num(s['sharpe'])} / {num(s['sortino'])}",
            f"  Max drawdown     {pct(s['max_drawdown'])}",
            f"  Trades           {s['trades']}   win rate {pct(s['win_rate'])}   profit factor {num(s['profit_factor'])}",
            f"  Fees             {num(s['fees'])}",
        ]
        return "\n".join(lines)

    def to_html(self, path: str | Path | None = None) -> str:
        text = render_html(self)
        if path:
            Path(path).write_text(text)
        return text


# ---------------------------------------------------------------------- HTML report

def _svg_line(series: list[tuple[str, list[float | None], str]], times: list[datetime], height: int = 220,
              width: int = 900, fmt=lambda v: f"{v:,.0f}") -> str:
    vals = [v for _, ys, _ in series for v in ys if v is not None]
    if not vals or len(times) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    if hi == lo:
        hi = lo + 1
    pad_l, pad_b = 70, 22
    w, h = width - pad_l - 10, height - pad_b - 10

    def xy(i, v):
        return pad_l + i / (len(times) - 1) * w, 10 + (hi - v) / (hi - lo) * h

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">']
    for j in range(5):
        v = lo + (hi - lo) * j / 4
        _, y = xy(0, v)
        parts.append(f'<line x1="{pad_l}" x2="{width - 10}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                     f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end">{html.escape(fmt(v))}</text>')
    for j in range(5):
        i = round((len(times) - 1) * j / 4)
        x, _ = xy(i, lo)
        parts.append(f'<text x="{x:.1f}" y="{height - 4}" text-anchor="middle">{times[i]:%Y-%m-%d}</text>')
    for name, ys, color in series:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(i, v) for i, v in enumerate(ys) if v is not None))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{pts}"><title>{html.escape(name)}</title></polyline>')
    parts.append("</svg>")
    legend = " ".join(f'<span class="key"><i style="background:{c}"></i>{html.escape(n)}</span>' for n, _, c in series)
    return f'<div class="legend">{legend}</div>' + "".join(parts)


def render_html(r: BacktestResult) -> str:
    s = r.stats
    pct = lambda v: "n/a" if v is None else f"{v * 100:,.2f}%"
    num = lambda v: "n/a" if v is None else ("∞" if v == math.inf else f"{v:,.2f}")
    tiles = [("Total return", pct(s["total_return"])), ("CAGR", pct(s["cagr"])), ("Sharpe", num(s["sharpe"])),
             ("Sortino", num(s["sortino"])), ("Max drawdown", pct(s["max_drawdown"])),
             ("Win rate", pct(s["win_rate"])), ("Profit factor", num(s["profit_factor"])),
             ("Trades", str(s["trades"])), ("Fees", "$" + num(s["fees"])),
             ("Benchmark", pct(s["benchmark_return"])), ("Beta", num(s["beta"])), ("Alpha", pct(s["alpha"]))]
    tile_html = "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in tiles)
    eq = _svg_line([("Strategy", r.equity, "#2563eb"), ("Benchmark", r.benchmark, "#9ca3af")], r.times)
    dd = _svg_line([("Drawdown", [d * 100 for d in r.drawdown()], "#dc2626")], r.times, height=160,
                   fmt=lambda v: f"{v:.1f}%")
    gk = _svg_line([("Delta (shares)", [g[1] for g in r.greeks], "#7c3aed")], r.times, height=160)
    th = _svg_line([("Theta ($/day)", [g[3] for g in r.greeks], "#059669"),
                    ("Vega ($/vol pt)", [g[4] for g in r.greeks], "#d97706")], r.times, height=160)
    rows = "".join(
        f"<tr><td>{t.entry_time:%Y-%m-%d}</td><td>{t.exit_time:%Y-%m-%d}</td><td>{html.escape(t.tag)}</td>"
        f"<td>{html.escape(', '.join(t.symbols))}</td><td class='{'pos' if t.pnl > 0 else 'neg'}'>{t.pnl:,.2f}</td>"
        f"<td>{t.fees:,.2f}</td></tr>" for t in r.trades[-500:])
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(r.algorithm_name)} backtest</title>
<style>
body{{font:14px/1.4 system-ui,sans-serif;margin:24px auto;max-width:960px;color:#111;padding:0 12px}}
h1{{font-size:20px}} h2{{font-size:15px;margin-top:28px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:8px}}
.tile{{border:1px solid #e5e7eb;border-radius:8px;padding:8px 10px}} .k{{color:#6b7280;font-size:12px}} .v{{font-size:18px;font-weight:600}}
.chart{{width:100%;height:auto}} .chart text{{font-size:11px;fill:#6b7280}} .grid{{stroke:#f1f5f9}}
.legend{{font-size:12px;color:#374151}} .key{{margin-right:14px}} .key i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px}}
table{{border-collapse:collapse;width:100%;font-size:12px}} td,th{{border-bottom:1px solid #f1f5f9;padding:4px 6px;text-align:left}}
.pos{{color:#059669}} .neg{{color:#dc2626}}
</style></head><body>
<h1>{html.escape(r.algorithm_name)}: {r.times[0]:%Y-%m-%d} to {r.times[-1]:%Y-%m-%d}</h1>
<div class="tiles">{tile_html}</div>
<h2>Equity</h2>{eq}<h2>Drawdown</h2>{dd}<h2>Portfolio delta</h2>{gk}<h2>Theta and vega</h2>{th}
<h2>Trades ({len(r.trades)})</h2><table><tr><th>Entry</th><th>Exit</th><th>Tag</th><th>Legs</th><th>P&amp;L</th><th>Fees</th></tr>{rows}</table>
</body></html>"""
