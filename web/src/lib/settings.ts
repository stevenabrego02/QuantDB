import { useSyncExternalStore } from 'react';

export interface Settings {
  apiUrl: string; // empty = use the built-in stub API
  riskFreeRate: number;
  defaultCash: number;
  defaultFees: number;
  editorFontSize: number;
}

const KEY = 'quantdb.settings';
const defaults: Settings = {
  apiUrl: (import.meta.env.VITE_API_URL as string | undefined) ?? '',
  riskFreeRate: 0.04,
  defaultCash: 100_000,
  defaultFees: 0.65,
  editorFontSize: 13,
};

let current: Settings = { ...defaults, ...JSON.parse(localStorage.getItem(KEY) ?? '{}') };
const listeners = new Set<() => void>();

export function getSettings(): Settings {
  return current;
}

export function saveSettings(patch: Partial<Settings>) {
  current = { ...current, ...patch };
  localStorage.setItem(KEY, JSON.stringify(current));
  listeners.forEach((l) => l());
}

export function useSettings(): Settings {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => current,
  );
}
