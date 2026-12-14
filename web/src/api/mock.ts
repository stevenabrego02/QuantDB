// Stub API: runs in the browser and makes up plausible data so the UI works
// before the Python engine exists. Every number here is synthetic.
import type {
  Backtest,
  BacktestRequest,
  BacktestSummary,
  Bar,
  Dataset,
  GreeksPoint,
  LogLine,
  OptionChain,
  OptionQuote,
  Order,
  SymbolInfo,
  Trade,
} from './types';
import type { Api } from './client';
import { hashString, rng } from '../lib/random';
import { blackScholes } from '../lib/blackscholes';
import { computeStats, withDrawdown } from '../lib/stats';

const delay = (ms = 120) => new Promise((r) => setTimeout(r, ms));

const ALL: { symbol: string; name: string; price: number; vol: number; drift: number }[] = [
  { symbol: 'SPY', name: 'SPDR S&P 500 ETF', price: 270, vol: 0.18, drift: 0.1 },
  { symbol: 'QQQ', name: 'Invesco QQQ Trust', price: 160, vol: 0.23, drift: 0.14 },
  { symbol: 'IWM', name: 'iShares Russell 2000 ETF', price: 155, vol: 0.24, drift: 0.05 },
  { symbol: 'DIA', name: 'SPDR Dow Jones ETF', price: 250, vol: 0.17, drift: 0.08 },
  { symbol: 'AAPL', name: 'Apple Inc.', price: 43, vol: 0.3, drift: 0.22 },
  { symbol: 'MSFT', name: 'Microsoft Corp.', price: 88, vol: 0.28, drift: 0.2 },
  { symbol: 'NVDA', name: 'NVIDIA Corp.', price: 5, vol: 0.5, drift: 0.45 },
  { symbol: 'TSLA', name: 'Tesla Inc.', price: 21, vol: 0.6, drift: 0.3 },
  { symbol: 'AMZN', name: 'Amazon.com Inc.', price: 60, vol: 0.33, drift: 0.13 },
  { symbol: 'META', name: 'Meta Platforms Inc.', price: 180, vol: 0.38, drift: 0.12 },
  { symbol: 'GOOGL', name: 'Alphabet Inc.', price: 54, vol: 0.29, drift: 0.15 },
  { symbol: 'AMD', name: 'Advanced Micro Devices', price: 10, vol: 0.5, drift: 0.35 },
  { symbol: 'GLD', name: 'SPDR Gold Shares', price: 125, vol: 0.14, drift: 0.07 },
  { symbol: 'TLT', name: 'iShares 20+ Year Treasury', price: 125, vol: 0.16, drift: -0.02 },
];

const UNIVERSE = ALL.filter((u) => u.symbol === 'SPY' || u.symbol === 'QQQ');

const DATASETS: Dataset[] = [
  {
    id: 'synthetic',
    name: 'Synthetic (Black-Scholes)',
    description:
      'Option chains priced with Black-Scholes and a volatility smile over simulated or Yahoo prices. Always available; good for testing logic, not for judging edge.',
    kind: 'mixed',
    source: 'built-in',
    start: '2018-01-02',
    end: '2026-12-11',
    symbols: UNIVERSE.length,
    status: 'ready',
  },
  {
    id: 'dolthub',
    name: 'DoltHub options',
    description:
      'Free end-of-day US option chains with IV and Greeks, kept as a versioned Dolt database (post-no-preference/options). Clone it with dolt and point the engine at it.',
    kind: 'options',
    source: 'https://www.dolthub.com/repositories/post-no-preference/options',
    start: '2019-02-09',
    end: null,
    symbols: 2,
    status: 'not_configured',
    notes: 'Coverage and symbol count are guesses until the data-sources thread confirms them.',
  },
  {
    id: 'yahoo',
    name: 'Yahoo Finance daily bars',
    description: 'Free daily OHLCV for US equities and ETFs (via yfinance). Underlying prices only, no historical chains.',
    kind: 'equities',
    source: 'https://finance.yahoo.com',
    start: '1993-01-29',
    end: null,
    symbols: 2,
    status: 'ready',
  },
  {
    id: 'csv',
    name: 'Your CSV files',
    description: 'Bring your own bars and chains as CSV files in QUANTDB_DATA_DIR. Columns are listed in docs/api.md.',
    kind: 'mixed',
    source: 'local',
    start: null,
    end: null,
    symbols: 0,
    status: 'not_configured',
  },
];

// ---------- prices ----------
const barCache = new Map<string, Bar[]>();

function tradingDays(start: string, end: string): string[] {
  const out: string[] = [];
  const d = new Date(start + 'T00:00:00Z');
  const e = new Date(end + 'T00:00:00Z');
  while (d <= e) {
    const wd = d.getUTCDay();
    if (wd !== 0 && wd !== 6) out.push(d.toISOString().slice(0, 10));
    d.setUTCDate(d.getUTCDate() + 1);
  }
  return out;
}

function allBars(symbol: string): Bar[] {
  const hit = barCache.get(symbol);
  if (hit) return hit;
  const meta = UNIVERSE.find((u) => u.symbol === symbol) ?? { price: 100, vol: 0.3, drift: 0.08 };
  const r = rng(hashString(symbol));
  const dt = 1 / 252;
  let p = meta.price;
  let vol = meta.vol;
  const bars: Bar[] = [];
  for (const t of tradingDays('2018-01-02', '2026-12-11')) {
    // mean-reverting stochastic vol so there are calm and stressed regimes
    vol = Math.max(0.05, vol + 3 * (meta.vol - vol) * dt + 0.6 * meta.vol * Math.sqrt(dt) * r.normal());
    const ret = (meta.drift - 0.5 * vol * vol) * dt + vol * Math.sqrt(dt) * r.normal();
    const open = p * (1 + 0.002 * r.normal());
    p = p * Math.exp(ret);
    const hi = Math.max(open, p) * (1 + Math.abs(0.006 * r.normal()));
    const lo = Math.min(open, p) * (1 - Math.abs(0.006 * r.normal()));
    bars.push({
      t,
      open: +open.toFixed(2),
      high: +hi.toFixed(2),
      low: +lo.toFixed(2),
      close: +p.toFixed(2),
      volume: Math.round(5e6 * (1 + Math.abs(r.normal()))),
    });
  }
  barCache.set(symbol, bars);
  return bars;
}

function priceOn(symbol: string, date: string): number {
  const bars = allBars(symbol);
  let lo = 0;
  let hi = bars.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (bars[mid].t <= date) lo = mid;
    else hi = mid - 1;
  }
  return bars[lo].close;
}

// ---------- options ----------
function thirdFriday(y: number, m: number): Date {
  const d = new Date(Date.UTC(y, m, 1));
  const offset = (5 - d.getUTCDay() + 7) % 7;
  return new Date(Date.UTC(y, m, 1 + offset + 14));
}

function expiriesFor(date: string): string[] {
  const d0 = new Date(date + 'T00:00:00Z');
  const set = new Set<string>();
  const f = new Date(d0);
  f.setUTCDate(f.getUTCDate() + ((5 - f.getUTCDay() + 7) % 7 || 7));
  for (let i = 0; i < 8; i++) {
    set.add(f.toISOString().slice(0, 10));
    f.setUTCDate(f.getUTCDate() + 7);
  }
  for (let i = 0; i < 14; i++) {
    const tf = thirdFriday(d0.getUTCFullYear(), d0.getUTCMonth() + i);
    if (tf > d0 && (i < 7 || i % 3 === 0)) set.add(tf.toISOString().slice(0, 10));
  }
  return [...set].sort();
}

function strikeStep(price: number) {
  return price < 25 ? 0.5 : price < 100 ? 1 : price < 250 ? 2.5 : 5;
}

function occ(symbol: string, expiry: string, type: 'call' | 'put', strike: number) {
  return `${symbol.padEnd(6, ' ')}${expiry.slice(2).replace(/-/g, '')}${type === 'call' ? 'C' : 'P'}${String(
    Math.round(strike * 1000),
  ).padStart(8, '0')}`;
}

export function buildChain(symbol: string, date: string, expiry: string, rf = 0.04): OptionChain {
  const S = priceOn(symbol, date);
  const meta = UNIVERSE.find((u) => u.symbol === symbol) ?? { vol: 0.3 };
  const T = Math.max((Date.parse(expiry) - Date.parse(date)) / (365 * 86_400_000), 1 / 365);
  const step = strikeStep(S);
  const atm = Math.round(S / step) * step;
  const r = rng(hashString(symbol + date + expiry));
  const rows: OptionQuote[] = [];
  const baseVol = meta.vol * (1 + 0.15 * Math.sin(hashString(date) % 360));
  for (let i = -20; i <= 20; i++) {
    const K = +(atm + i * step).toFixed(2);
    if (K <= 0) continue;
    const m = Math.log(K / S) / Math.sqrt(Math.max(T, 0.02));
    const iv = Math.max(0.05, baseVol * (1 - 0.35 * m + 0.5 * m * m) * (1 + 0.1 / Math.sqrt(T * 12 + 1)));
    for (const type of ['call', 'put'] as const) {
      const g = blackScholes(type, S, K, T, iv, rf);
      const spread = Math.max(0.01, g.price * 0.04 + 0.02);
      const mid = Math.max(g.price, 0.01);
      const liquidity = Math.exp(-Math.abs(i) / 8);
      rows.push({
        contract: occ(symbol, expiry, type, K),
        strike: K,
        type,
        expiry,
        bid: +Math.max(0, mid - spread / 2).toFixed(2),
        ask: +(mid + spread / 2).toFixed(2),
        last: +(mid + (r.next() - 0.5) * spread).toFixed(2),
        volume: Math.round(liquidity * 4000 * r.next()),
        open_interest: Math.round(liquidity * 30000 * (0.3 + r.next())),
        iv,
        delta: g.delta,
        gamma: g.gamma,
        theta: g.theta,
        vega: g.vega,
      });
    }
  }
  return { symbol, date, underlying_price: S, expiry, rows };
}

// ---------- backtests ----------
const BT_KEY = 'quantdb.mock.backtests';
const RUN_MS = 4000;
const runs: Map<string, Backtest> = new Map(
  (JSON.parse(localStorage.getItem(BT_KEY) ?? '[]') as Backtest[]).map((b) => [b.id, b]),
);
const persist = () => {
  const done = [...runs.values()]
    .filter((b) => b.status !== 'running' && b.status !== 'queued')
    .sort((a, b) => b.created_at.localeCompare(a.created_at))
    .slice(0, 40);
  localStorage.setItem(BT_KEY, JSON.stringify(done));
};

function simulate(req: BacktestRequest): Omit<Backtest, keyof BacktestSummary | 'request'> & { stats: Backtest['stats'] } {
  const sym = req.symbols[0] ?? 'SPY';
  const bars = allBars(sym).filter((b) => b.t >= req.start && b.t <= req.end);
  if (bars.length < 5) throw new Error(`No data for ${sym} between ${req.start} and ${req.end}`);
  const r = rng(hashString(req.code + JSON.stringify({ ...req, name: '' })));
  const isShortPremium = /iron_condor|sell\(|, -1|short|wheel|covered/i.test(req.code);
  const contracts = Math.max(1, Math.round(req.cash / 50_000));
  const trades: Trade[] = [];
  const orders: Order[] = [];
  const logs: LogLine[] = [];
  const greeks: GreeksPoint[] = [];
  let cash = req.cash;
  let open: { entryIdx: number; exitIdx: number; strikeLo: number; strikeHi: number; credit: number; tag: string } | null =
    null;
  let oid = 1;
  const points: { t: string; equity: number; benchmark: number }[] = [];
  const b0 = bars[0].close;
  logs.push({ t: bars[0].t, level: 'info', msg: `Initialized ${sym} with cash ${req.cash.toLocaleString()}` });
  logs.push({ t: bars[0].t, level: 'debug', msg: `Dataset: ${req.dataset}; broker ${req.broker ?? 'schwab'}; settlement ${req.settlement ?? 'close'}; slippage ${req.slippage}` });

  for (let i = 0; i < bars.length; i++) {
    const S = bars[i].close;
    let mtm = 0;
    if (!open && i < bars.length - 5) {
      const width = S * (0.04 + 0.02 * r.next());
      const credit = (S * 0.0045 + r.next() * S * 0.002) * 100 * contracts;
      const hold = 18 + Math.floor(r.next() * 12);
      open = {
        entryIdx: i,
        exitIdx: Math.min(i + hold, bars.length - 1),
        strikeLo: S - width,
        strikeHi: S + width,
        credit: isShortPremium ? credit : -credit,
        tag: isShortPremium ? 'iron condor' : 'long straddle',
      };
      const fee = (req.fees ?? 0.65) * 4 * contracts;
      cash += open.credit - fee;
      const exp = bars[open.exitIdx].t;
      orders.push({
        id: oid++,
        time: bars[i].t + 'T15:45:00Z',
        type: 'combo_limit',
        status: 'filled',
        legs: [
          { symbol: occ(sym, exp, 'put', Math.round(open.strikeLo) - 5), quantity: contracts, price: +(credit / 400 / contracts * 0.4).toFixed(2) },
          { symbol: occ(sym, exp, 'put', Math.round(open.strikeLo)), quantity: -contracts, price: +(credit / 200 / contracts).toFixed(2) },
          { symbol: occ(sym, exp, 'call', Math.round(open.strikeHi)), quantity: -contracts, price: +(credit / 200 / contracts).toFixed(2) },
          { symbol: occ(sym, exp, 'call', Math.round(open.strikeHi) + 5), quantity: contracts, price: +(credit / 400 / contracts * 0.4).toFixed(2) },
        ].map((l) => (isShortPremium ? l : { ...l, quantity: -l.quantity })),
        fee,
        tag: 'open ' + open.tag,
      });
      logs.push({ t: bars[i].t, level: 'info', msg: `Opened ${open.tag} x${contracts}, ${isShortPremium ? 'credit' : 'debit'} $${Math.abs(open.credit).toFixed(0)}` });
    }
    if (open) {
      const elapsed = (i - open.entryIdx) / Math.max(open.exitIdx - open.entryIdx, 1);
      const breach = Math.max(0, S - open.strikeHi, open.strikeLo - S);
      const lossNow = Math.min(breach * 100 * contracts, Math.abs(open.credit) * 2.5);
      // value of the position to close it, as a liability for short premium
      const liability = isShortPremium
        ? Math.abs(open.credit) * (1 - elapsed) * 0.9 + lossNow
        : -(Math.abs(open.credit) * (1 - elapsed) * 0.8 + breach * 100 * contracts);
      mtm = -liability;
      const sgn = isShortPremium ? 1 : -1;
      greeks.push({
        t: bars[i].t,
        delta: +((S - (open.strikeLo + open.strikeHi) / 2) / S * -40 * contracts * sgn + r.normal() * 2).toFixed(2),
        gamma: +(-0.9 * contracts * sgn * (1 + elapsed)).toFixed(3),
        theta: +(Math.abs(open.credit) / 30 * sgn * (0.6 + elapsed)).toFixed(2),
        vega: +(-Math.abs(open.credit) * 0.35 * sgn * (1 - elapsed)).toFixed(2),
      });
      const takeProfit = isShortPremium && liability < Math.abs(open.credit) * 0.5 && elapsed > 0.3;
      if (i === open.exitIdx || takeProfit) {
        const fee = (req.fees ?? 0.65) * 4 * contracts;
        const slip = req.slippage * 0.02 * Math.abs(open.credit);
        cash += -liability - fee - slip;
        const pnl = open.credit - liability - fee * 2 - slip;
        trades.push({
          symbol: `${sym} ${open.tag}`,
          entry_time: bars[open.entryIdx].t + 'T15:45:00Z',
          exit_time: bars[i].t + 'T15:45:00Z',
          pnl: +pnl.toFixed(2),
          fees: fee * 2,
          tag: takeProfit ? 'take profit' : 'expiry',
        });
        orders.push({
          id: oid++,
          time: bars[i].t + 'T15:45:00Z',
          type: 'combo_market',
          status: 'filled',
          legs: orders[orders.length - 1].legs.map((l) => ({ ...l, quantity: -l.quantity })),
          fee,
          tag: 'close ' + open.tag,
        });
        logs.push({
          t: bars[i].t,
          level: pnl < 0 ? 'warn' : 'info',
          msg: `Closed ${open.tag} (${takeProfit ? 'take profit' : 'expiry'}) P&L $${pnl.toFixed(0)}`,
        });
        open = null;
        mtm = 0;
      }
    } else {
      greeks.push({ t: bars[i].t, delta: 0, gamma: 0, theta: 0, vega: 0 });
    }
    points.push({ t: bars[i].t, equity: +(cash + mtm).toFixed(2), benchmark: +((req.cash * S) / b0).toFixed(2) });
  }
  logs.push({ t: bars[bars.length - 1].t, level: 'info', msg: `Algorithm finished. Final equity $${points[points.length - 1].equity.toFixed(0)}` });
  const equity = withDrawdown(points);
  return { equity, trades, orders, greeks, logs, error: null, stats: computeStats(equity, trades) };
}

function summary(b: Backtest): BacktestSummary {
  const { id, name, status, progress, created_at, start, end, dataset, stats } = b;
  return { id, name, status, progress, created_at, start, end, dataset, stats };
}

function tick(b: Backtest): Backtest {
  if (b.status !== 'running' && b.status !== 'queued') return b;
  const elapsed = Date.now() - Date.parse(b.created_at);
  if (elapsed < RUN_MS) {
    const progress = Math.min(elapsed / RUN_MS, 0.99);
    const shown = Math.floor(progress * 6);
    const logs: LogLine[] = ([
      { t: new Date().toISOString(), level: 'info', msg: 'Compiling algorithm...' },
      { t: new Date().toISOString(), level: 'info', msg: `Loading ${b.request.dataset} data for ${b.request.symbols.join(', ')}` },
      { t: new Date().toISOString(), level: 'info', msg: 'Warming up indicators' },
      { t: new Date().toISOString(), level: 'info', msg: `Simulating ${b.start} to ${b.end}` },
      { t: new Date().toISOString(), level: 'info', msg: 'Processing fills and assignments' },
      { t: new Date().toISOString(), level: 'info', msg: 'Computing statistics' },
    ] as LogLine[]).slice(0, shown + 1);
    return { ...b, status: 'running', progress, logs };
  }
  let next: Backtest;
  if (!/class\s+\w+\s*\(\s*Algorithm\s*\)/.test(b.request.code)) {
    next = {
      ...b,
      status: 'failed',
      progress: 1,
      error: 'No Algorithm subclass found. Define `class MyStrategy(Algorithm):` in your code.',
      logs: [{ t: new Date().toISOString(), level: 'error', msg: 'Compile error: no Algorithm subclass found' }],
    };
  } else {
    try {
      next = { ...b, ...simulate(b.request), status: 'completed', progress: 1 };
    } catch (e) {
      next = { ...b, status: 'failed', progress: 1, error: String((e as Error).message) };
    }
  }
  runs.set(b.id, next);
  persist();
  return next;
}

function guard(symbol: string) {
  if (!UNIVERSE.some((u) => u.symbol === symbol)) throw new Error(`400: only SPY and QQQ are supported, not ${symbol}`);
}

export const mockApi: Api = {
  mode: 'stub',
  async info() {
    await delay(30);
    return { version: '0.1.0', engine: 'stub (in-browser, synthetic data)' };
  },
  async datasets() {
    await delay();
    return DATASETS;
  },
  async brokers() {
    await delay(30);
    return [
      { id: 'schwab', description: 'Charles Schwab / thinkorswim: $0.65 per option contract plus regulatory fees.' },
      { id: 'ibkr', description: 'Interactive Brokers tiered pricing (stub guess).' },
      { id: 'tastytrade', description: 'tastytrade: $1 to open, free to close, capped per leg (stub guess).' },
      { id: 'zero', description: 'No commissions.' },
    ];
  },
  async symbols(q = '') {
    await delay(60);
    const s = q.trim().toUpperCase();
    return UNIVERSE.filter((u) => !s || u.symbol.includes(s) || u.name.toUpperCase().includes(s)).map<SymbolInfo>((u) => ({
      symbol: u.symbol,
      name: u.name,
      has_options: true,
      datasets: ['synthetic', 'dolthub', 'yahoo'],
    }));
  },
  async bars(symbol, start, end) {
    await delay();
    guard(symbol);
    return allBars(symbol).filter((b) => b.t >= start && b.t <= end);
  },
  async expiries(symbol, date) {
    await delay(60);
    guard(symbol);
    return expiriesFor(date);
  },
  async chain(symbol, date, expiry) {
    await delay();
    guard(symbol);
    return buildChain(symbol, date, expiry);
  },
  async createBacktest(req) {
    await delay();
    const id = crypto.randomUUID().slice(0, 8);
    const b: Backtest = {
      id,
      name: req.name,
      status: 'queued',
      progress: 0,
      created_at: new Date().toISOString(),
      start: req.start,
      end: req.end,
      dataset: req.dataset,
      stats: null,
      request: req,
      error: null,
      equity: [],
      trades: [],
      orders: [],
      greeks: [],
      logs: [],
    };
    runs.set(id, b);
    return { id };
  },
  async listBacktests() {
    await delay(60);
    return [...runs.values()].map(tick).map(summary).sort((a, b) => b.created_at.localeCompare(a.created_at));
  },
  async getBacktest(id) {
    await delay(60);
    const b = runs.get(id);
    if (!b) throw new Error(`Backtest ${id} not found`);
    return tick(b);
  },
  async cancelBacktest(id) {
    const b = runs.get(id);
    if (b && (b.status === 'running' || b.status === 'queued')) {
      runs.set(id, { ...b, status: 'cancelled', progress: b.progress });
      persist();
    }
  },
  async deleteBacktest(id) {
    runs.delete(id);
    persist();
  },
};
