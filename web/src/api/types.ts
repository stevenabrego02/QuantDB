// Shared API types. docs/api.md is the source of truth; keep the two in step.

export type OptionType = 'call' | 'put';

/** close: buy back / sell options on expiry day, never exercise. physical: deliver shares. cash: cash-settle intrinsic. */
export type Settlement = 'close' | 'physical' | 'cash';

export interface Broker {
  id: string;
  description: string;
}

export interface Dataset {
  id: string; // "synthetic" | "dolthub" | "csv" | ...
  name: string;
  description: string;
  kind: 'options' | 'equities' | 'mixed';
  source: string; // e.g. a URL
  start: string | null; // ISO date of earliest data
  end: string | null;
  symbols: number; // count of symbols covered
  status: 'ready' | 'not_configured' | 'syncing' | 'error';
  notes?: string;
}

export interface SymbolInfo {
  symbol: string;
  name: string;
  has_options: boolean;
  datasets: string[];
}

export interface Bar {
  t: string; // ISO date
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface OptionQuote {
  contract: string; // OCC-style symbol, e.g. SPY  240119C00450000
  strike: number;
  type: OptionType;
  expiry: string;
  bid: number;
  ask: number;
  last: number;
  volume: number;
  open_interest: number;
  iv: number; // fraction, 0.2 = 20%
  delta: number;
  gamma: number;
  theta: number; // per calendar day, in option price units
  vega: number; // per 1 vol point (0.01)
}

export interface OptionChain {
  symbol: string;
  date: string;
  underlying_price: number;
  expiry: string;
  rows: OptionQuote[];
}

export interface BacktestRequest {
  name: string;
  code: string;
  start: string;
  end: string;
  cash: number;
  symbols: string[];
  dataset: string;
  fees: number | null; // per contract, USD; null = the broker's fee schedule
  broker?: string; // fee preset: schwab (default) | ibkr | tastytrade | zero
  settlement?: Settlement;
  margin?: 'cash' | 'portfolio';
  slippage: number; // fraction of the bid-ask spread paid, 0..1
  benchmark?: string;
  parameters?: Record<string, number | string>;
}

export type BacktestStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export interface BacktestStats {
  total_return: number;
  cagr: number;
  sharpe: number;
  sortino: number;
  max_drawdown: number;
  volatility: number;
  win_rate: number;
  profit_factor: number;
  trades: number;
  fees: number;
  final_equity: number;
  benchmark_return: number;
  [extra: string]: number;
}

export interface EquityPoint {
  t: string;
  equity: number;
  benchmark: number;
  drawdown: number; // <= 0, fraction
}

export interface Trade {
  symbol: string; // one symbol, or several legs joined with ", "
  entry_time: string;
  exit_time: string | null;
  pnl: number;
  fees: number;
  tag: string;
}

export interface OrderLeg {
  symbol: string;
  quantity: number;
  price: number;
}

export interface Order {
  id: number;
  time: string;
  type: string;
  status: string;
  legs: OrderLeg[];
  fee: number;
  tag: string;
}

export interface GreeksPoint {
  t: string;
  delta: number;
  gamma: number;
  theta: number;
  vega: number;
}

export interface LogLine {
  t: string;
  level: 'info' | 'warn' | 'error' | 'debug';
  msg: string;
}

export interface BacktestSummary {
  id: string;
  name: string;
  status: BacktestStatus;
  progress: number; // 0..1
  created_at: string;
  start: string;
  end: string;
  dataset: string;
  stats: BacktestStats | null;
}

export interface Backtest extends BacktestSummary {
  request: BacktestRequest;
  error: string | null;
  traceback?: string | null;
  equity: EquityPoint[];
  trades: Trade[];
  orders: Order[];
  greeks: GreeksPoint[];
  logs: LogLine[];
  charts?: Record<string, Record<string, { t: string; v: number }[]>>; // from self.plot()
}

export interface ApiInfo {
  version: string;
  engine: string;
}
