// The platform trades SPY and QQQ options only (Steven's choice, 2026-12-14).
export const SYMBOLS = ['SPY', 'QQQ'] as const;
export type Sym = (typeof SYMBOLS)[number];
