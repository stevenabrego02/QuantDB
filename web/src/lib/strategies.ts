// Strategies are kept in the browser (localStorage) for now.
// GUESS: a later version may store them on the server or in the repo.
import { useSyncExternalStore } from 'react';
import { templates } from './templates';
import type { Settlement } from '../api/types';

export interface Strategy {
  id: string;
  name: string;
  code: string;
  updated_at: string;
  symbols: string[];
  start: string;
  end: string;
  cash: number;
  dataset: string;
  fees: number | null; // null = broker's schedule
  slippage: number;
  broker: string;
  settlement: Settlement;
  margin: 'cash' | 'portfolio';
}

const KEY = 'quantdb.strategies.v2';
const listeners = new Set<() => void>();

function seed(): Strategy[] {
  const now = new Date().toISOString();
  return templates
    .filter((t) => t.id !== 'blank')
    .slice(0, 3)
    .map((t) => newStrategyFrom(t.name, t.code, now));
}

export function newStrategyFrom(name: string, code: string, now = new Date().toISOString()): Strategy {
  const sym = /add_(?:equity|option)\("([A-Z.]+)"/.exec(code)?.[1] ?? 'SPY';
  const start = /set_start_date\((\d+),\s*(\d+),\s*(\d+)\)/.exec(code);
  const end = /set_end_date\((\d+),\s*(\d+),\s*(\d+)\)/.exec(code);
  const cash = /set_cash\(([\d_]+)\)/.exec(code);
  const d = (m: RegExpExecArray | null, fb: string) =>
    m ? `${m[1]}-${m[2].padStart(2, '0')}-${m[3].padStart(2, '0')}` : fb;
  return {
    id: crypto.randomUUID(),
    name,
    code,
    updated_at: now,
    symbols: [sym],
    start: d(start, '2023-01-01'),
    end: d(end, '2023-12-31'),
    cash: cash ? Number(cash[1].replace(/_/g, '')) : 100_000,
    dataset: 'synthetic',
    fees: null,
    slippage: 0.5,
    broker: 'schwab',
    settlement: 'close',
    margin: 'cash',
  };
}

let cache: Strategy[] = (() => {
  const raw = localStorage.getItem(KEY);
  if (raw) return (JSON.parse(raw) as Strategy[]).map((s) => ({ ...s, broker: s.broker ?? 'schwab', settlement: s.settlement ?? ('close' as Settlement), margin: s.margin ?? 'cash' }));
  const s = seed();
  localStorage.setItem(KEY, JSON.stringify(s));
  return s;
})();

function commit(next: Strategy[]) {
  cache = next;
  localStorage.setItem(KEY, JSON.stringify(next));
  listeners.forEach((l) => l());
}

export function useStrategies(): Strategy[] {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => cache,
  );
}

export function saveStrategy(s: Strategy) {
  const updated = { ...s, updated_at: new Date().toISOString() };
  const exists = cache.some((x) => x.id === s.id);
  commit(exists ? cache.map((x) => (x.id === s.id ? updated : x)) : [updated, ...cache]);
  return updated;
}

export function deleteStrategy(id: string) {
  commit(cache.filter((x) => x.id !== id));
}
