const bad = (v: number | null | undefined): v is null | undefined => v == null || !Number.isFinite(v);

export const usd = (v: number, digits = 0) =>
  bad(v) ? '—' : (v < 0 ? '-$' : '$') +
  Math.abs(v).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const pct = (v: number, digits = 2) => bad(v) ? '—' : `${(v * 100).toFixed(digits)}%`;

export const num = (v: number, digits = 2) =>
  bad(v) ? '—' : v.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const signed = (v: number, digits = 2) => (v > 0 ? '+' : '') + num(v, digits);

export const shortDate = (iso: string) => iso.slice(0, 10);

export const dateTime = (iso: string) => new Date(iso).toLocaleString();

export const compact = (v: number) =>
  bad(v) ? '—' : Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 }).format(v);

export function toCsv(rows: Record<string, unknown>[]): string {
  if (!rows.length) return '';
  const cols = Object.keys(rows[0]);
  const esc = (v: unknown) => {
    const s = v == null ? '' : typeof v === 'object' ? JSON.stringify(v) : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(','))].join('\n');
}

export function download(filename: string, content: string, type = 'text/csv') {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
