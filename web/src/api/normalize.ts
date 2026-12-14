// Adapts the engine's FastAPI responses (quantdb/server.py) to the UI's types.
// The engine's shapes differ from docs/api.md in a few names; this keeps both working.
/* eslint-disable @typescript-eslint/no-explicit-any */
import type { Backtest, BacktestStats, BacktestSummary, Dataset, LogLine, OptionChain, SymbolInfo, Trade } from './types';

export function dataset(d: any): Dataset {
  return {
    kind: 'mixed',
    source: '',
    start: null,
    end: null,
    symbols: 0,
    status: 'ready',
    ...d,
    description: d.description ?? '',
  };
}

export function symbol(s: any): SymbolInfo {
  if (typeof s === 'string') return { symbol: s, name: '', has_options: true, datasets: [] };
  return { name: '', has_options: true, datasets: [], ...s };
}

export function chain(c: any, expiry: string): OptionChain {
  return {
    ...c,
    expiry: c.expiry ?? expiry,
    rows: (c.rows ?? []).map((r: any) => ({ ...r, contract: r.contract ?? r.symbol, expiry: r.expiry ?? expiry })),
  };
}

function stats(s: any): BacktestStats | null {
  if (!s) return null;
  return { ...s, profit_factor: s.profit_factor == null ? Infinity : s.profit_factor };
}

export function summary(b: any): BacktestSummary {
  return { progress: b.status === 'completed' ? 1 : 0, ...b, stats: stats(b.stats) };
}

export function backtest(b: any): Backtest {
  const request = b.request ?? {
    name: b.name,
    code: b.code ?? '',
    start: b.start,
    end: b.end,
    cash: b.stats?.start_equity ?? b.cash ?? 0,
    symbols: b.symbols ?? [],
    dataset: b.dataset,
    fees: b.fees ?? 0,
    slippage: b.slippage ?? 0,
    broker: b.broker,
    settlement: b.settlement,
    margin: b.margin,
  };
  const trades: Trade[] = (b.trades ?? []).map((t: any) => ({
    ...t,
    symbol: t.symbol ?? (t.symbols ?? []).join(', ') ?? t.group,
  }));
  const logs: LogLine[] = (b.logs ?? []).map((l: any) => ({
    t: l.t ?? l.time ?? '',
    level: (l.level ?? 'info').toLowerCase().replace('warning', 'warn'),
    msg: l.msg ?? l.message ?? '',
  }));
  const charts: Backtest['charts'] = {};
  for (const [name, c] of Object.entries<any>(b.charts ?? {})) {
    charts[name] = {};
    for (const [series, pts] of Object.entries<any>(c.series ?? c)) {
      charts[name][series] = (pts as any[]).map((p) => ({ t: p.t, v: p.v ?? p.value }));
    }
  }
  return {
    progress: b.status === 'completed' ? 1 : 0,
    equity: [],
    orders: [],
    greeks: [],
    error: null,
    ...b,
    request,
    stats: stats(b.stats),
    trades,
    logs,
    charts,
  } as Backtest;
}
