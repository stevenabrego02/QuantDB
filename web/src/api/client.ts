import type {
  ApiInfo,
  Broker,
  Backtest,
  BacktestRequest,
  BacktestSummary,
  Bar,
  Dataset,
  OptionChain,
  SymbolInfo,
} from './types';
import { mockApi } from './mock';
import * as N from './normalize';
import { getSettings } from '../lib/settings';

export interface Api {
  mode: 'stub' | 'http';
  info(): Promise<ApiInfo>;
  datasets(): Promise<Dataset[]>;
  brokers(): Promise<Broker[]>;
  symbols(q?: string): Promise<SymbolInfo[]>;
  bars(symbol: string, start: string, end: string, dataset?: string): Promise<Bar[]>;
  expiries(symbol: string, date: string, dataset?: string): Promise<string[]>;
  chain(symbol: string, date: string, expiry: string, dataset?: string): Promise<OptionChain>;
  createBacktest(req: BacktestRequest): Promise<{ id: string }>;
  listBacktests(): Promise<BacktestSummary[]>;
  getBacktest(id: string): Promise<Backtest>;
  cancelBacktest(id: string): Promise<void>;
  deleteBacktest(id: string): Promise<void>;
}

function httpApi(base: string): Api {
  const root = base.replace(/\/$/, '');
  async function call<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(root + path, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const body = await res.json();
        detail = body.detail ?? JSON.stringify(body);
      } catch {
        /* not JSON */
      }
      throw new Error(`${res.status}: ${detail}`);
    }
    if (res.status === 204) return undefined as T;
    return res.json() as Promise<T>;
  }
  const qs = (o: Record<string, string>) => new URLSearchParams(o).toString();
  const ds = (d?: string): Record<string, string> => (d ? { dataset: d } : {});
  return {
    mode: 'http',
    info: async () => {
      const h = await call<Record<string, string>>('/api/health');
      return { version: h.version ?? '', engine: h.engine ?? 'quantdb' };
    },
    datasets: async () => (await call<unknown[]>('/api/datasets')).map(N.dataset),
    brokers: () => call('/api/brokers'),
    symbols: async (q = '') => (await call<unknown[]>(`/api/symbols?${qs({ q })}`)).map(N.symbol),
    bars: (symbol, start, end, dataset) => call(`/api/bars?${qs({ symbol, start, end, ...ds(dataset) })}`),
    expiries: (symbol, date, dataset) => call(`/api/expiries?${qs({ symbol, date, ...ds(dataset) })}`),
    chain: async (symbol, date, expiry, dataset) =>
      N.chain(await call(`/api/chain?${qs({ symbol, date, expiry, ...ds(dataset) })}`), expiry),
    createBacktest: (req) => call('/api/backtests', { method: 'POST', body: JSON.stringify(req) }),
    listBacktests: async () => (await call<unknown[]>('/api/backtests')).map(N.summary),
    getBacktest: async (id) => N.backtest(await call(`/api/backtests/${encodeURIComponent(id)}`)),
    cancelBacktest: (id) => call(`/api/backtests/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),
    deleteBacktest: (id) => call(`/api/backtests/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  };
}

let cached: { url: string; api: Api } | null = null;

/** The stub API when no server URL is set in Settings, otherwise the engine's HTTP API. */
export function api(): Api {
  const url = getSettings().apiUrl.trim();
  if (!url) return mockApi;
  if (cached?.url !== url) cached = { url, api: httpApi(url) };
  return cached.api;
}
