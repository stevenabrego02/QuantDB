import type { BacktestStats, EquityPoint, Trade } from '../api/types';

export function computeStats(
  equity: EquityPoint[],
  trades: Trade[],
  rf = 0.04,
): BacktestStats {
  const n = equity.length;
  const first = equity[0]?.equity ?? 1;
  const last = equity[n - 1]?.equity ?? first;
  const rets: number[] = [];
  for (let i = 1; i < n; i++) rets.push(equity[i].equity / equity[i - 1].equity - 1);
  const mean = rets.reduce((a, b) => a + b, 0) / Math.max(rets.length, 1);
  const sd = Math.sqrt(rets.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(rets.length - 1, 1));
  const downside = Math.sqrt(
    rets.reduce((a, b) => a + Math.min(b, 0) ** 2, 0) / Math.max(rets.length - 1, 1),
  );
  const rfDaily = rf / 252;
  const days = n > 1 ? (Date.parse(equity[n - 1].t) - Date.parse(equity[0].t)) / 86_400_000 : 1;
  const years = Math.max(days / 365.25, 1 / 365.25);
  const wins = trades.filter((t) => t.pnl > 0);
  const losses = trades.filter((t) => t.pnl <= 0);
  const grossWin = wins.reduce((a, t) => a + t.pnl, 0);
  const grossLoss = -losses.reduce((a, t) => a + t.pnl, 0);
  const b0 = equity[0]?.benchmark ?? 1;
  const b1 = equity[n - 1]?.benchmark ?? b0;
  return {
    total_return: last / first - 1,
    cagr: (last / first) ** (1 / years) - 1,
    sharpe: sd > 0 ? ((mean - rfDaily) / sd) * Math.sqrt(252) : 0,
    sortino: downside > 0 ? ((mean - rfDaily) / downside) * Math.sqrt(252) : 0,
    max_drawdown: Math.min(0, ...equity.map((p) => p.drawdown)),
    volatility: sd * Math.sqrt(252),
    win_rate: trades.length ? wins.length / trades.length : 0,
    profit_factor: grossLoss > 0 ? grossWin / grossLoss : grossWin > 0 ? Infinity : 0,
    trades: trades.length,
    fees: trades.reduce((a, t) => a + t.fees, 0),
    final_equity: last,
    benchmark_return: b1 / b0 - 1,
    avg_win: wins.length ? grossWin / wins.length : 0,
    avg_loss: losses.length ? -grossLoss / losses.length : 0,
  };
}

export function withDrawdown(points: { t: string; equity: number; benchmark: number }[]): EquityPoint[] {
  let peak = -Infinity;
  return points.map((p) => {
    peak = Math.max(peak, p.equity);
    return { ...p, drawdown: p.equity / peak - 1 };
  });
}

/** Monthly returns as {year: {month(0-11): return}} */
export function monthlyReturns(equity: EquityPoint[]): Map<number, Map<number, number>> {
  const out = new Map<number, Map<number, number>>();
  let prevClose: number | null = null;
  let curKey = '';
  let monthStart = 0;
  let lastVal = 0;
  const flush = () => {
    if (!curKey) return;
    const [y, m] = curKey.split('-').map(Number);
    if (!out.has(y)) out.set(y, new Map());
    out.get(y)!.set(m, lastVal / monthStart - 1);
  };
  for (const p of equity) {
    const key = `${p.t.slice(0, 4)}-${Number(p.t.slice(5, 7)) - 1}`;
    if (key !== curKey) {
      flush();
      curKey = key;
      monthStart = prevClose ?? p.equity;
    }
    lastVal = p.equity;
    prevClose = p.equity;
  }
  flush();
  return out;
}
