// Chart building blocks. Colors come from CSS variables in index.css (dark palette
// from the dataviz reference instance), so charts and UI share one set of tokens.
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { EquityPoint, GreeksPoint } from '../api/types';
import { compact, num, pct, usd } from '../lib/format';
import { monthlyReturns } from '../lib/stats';

export const C = {
  s1: 'var(--series-1)',
  s2: 'var(--series-2)',
  s3: 'var(--series-3)',
  neg: 'var(--series-8)',
  grid: 'var(--grid)',
  axis: 'var(--axis)',
  ink2: 'var(--text-secondary)',
};

const axisProps = {
  stroke: C.axis,
  tick: { fill: C.ink2, fontSize: 11 },
  tickLine: false,
} as const;

const tooltipProps = {
  contentStyle: {
    background: 'var(--surface-2)',
    border: '1px solid var(--border)',
    borderRadius: 6,
    fontSize: 12,
    color: 'var(--text-primary)',
  },
  labelStyle: { color: 'var(--text-secondary)' },
  cursor: { stroke: 'var(--axis)', strokeWidth: 1 },
  labelFormatter: (l: unknown) => String(l).slice(0, 10),
} as const;

const tickDate = (t: string) => t.slice(0, 7);

export function EquityChart({ data, height = 280, compareTo }: { data: EquityPoint[]; height?: number; compareTo?: { name: string; data: EquityPoint[] }[] }) {
  if (compareTo?.length) return <CompareChart runs={compareTo} height={height} />;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 8 }}>
        <CartesianGrid stroke={C.grid} vertical={false} />
        <XAxis dataKey="t" {...axisProps} tickFormatter={tickDate} minTickGap={40} />
        <YAxis {...axisProps} tickFormatter={(v) => '$' + compact(v)} domain={['auto', 'auto']} width={56} />
        <Tooltip {...tooltipProps} formatter={(v) => usd(Number(v))} />
        <Legend wrapperStyle={{ fontSize: 12, color: 'var(--text-secondary)' }} iconType="plainline" />
        <Line type="linear" dataKey="equity" name="Strategy" stroke={C.s1} strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line type="linear" dataKey="benchmark" name="Benchmark (buy and hold)" stroke={C.s2} strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

const SERIES = ['var(--series-1)', 'var(--series-2)', 'var(--series-3)'];

/** Equity curves of up to 3 backtests, indexed to 100 so different starting cash compares fairly. */
export function CompareChart({ runs, height = 300 }: { runs: { name: string; data: EquityPoint[] }[]; height?: number }) {
  const byDate = new Map<string, Record<string, number | string>>();
  runs.forEach((r, i) => {
    const base = r.data[0]?.equity || 1;
    for (const p of r.data) {
      const row = byDate.get(p.t) ?? { t: p.t };
      row[`r${i}`] = (p.equity / base) * 100;
      byDate.set(p.t, row);
    }
  });
  const rows = [...byDate.values()].sort((a, b) => String(a.t).localeCompare(String(b.t)));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 0, left: 8 }}>
        <CartesianGrid stroke={C.grid} vertical={false} />
        <XAxis dataKey="t" {...axisProps} tickFormatter={tickDate} minTickGap={40} />
        <YAxis {...axisProps} domain={['auto', 'auto']} width={48} />
        <Tooltip {...tooltipProps} formatter={(v) => num(Number(v), 1)} />
        <Legend wrapperStyle={{ fontSize: 12 }} iconType="plainline" />
        <ReferenceLine y={100} stroke={C.axis} />
        {runs.slice(0, 3).map((r, i) => (
          <Line key={i} dataKey={`r${i}`} name={r.name} stroke={SERIES[i]} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export function DrawdownChart({ data, height = 160 }: { data: EquityPoint[]; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 8 }}>
        <CartesianGrid stroke={C.grid} vertical={false} />
        <XAxis dataKey="t" {...axisProps} tickFormatter={tickDate} minTickGap={40} />
        <YAxis {...axisProps} tickFormatter={(v) => pct(v, 1)} width={56} />
        <Tooltip {...tooltipProps} formatter={(v) => pct(Number(v))} />
        <Area type="linear" dataKey="drawdown" name="Drawdown" stroke={C.neg} fill={C.neg} fillOpacity={0.25} strokeWidth={2} isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

/** One small chart per Greek: they have different units, so no shared axis. */
export function GreekChart({ data, k, label, height = 150 }: { data: GreeksPoint[]; k: keyof Omit<GreeksPoint, 't'>; label: string; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 8 }}>
        <CartesianGrid stroke={C.grid} vertical={false} />
        <XAxis dataKey="t" {...axisProps} tickFormatter={tickDate} minTickGap={40} />
        <YAxis {...axisProps} width={56} tickFormatter={(v) => compact(v)} />
        <ReferenceLine y={0} stroke={C.axis} />
        <Tooltip {...tooltipProps} formatter={(v) => num(Number(v), 2)} />
        <Area type="stepAfter" dataKey={k} name={label} stroke={C.s1} fill={C.s1} fillOpacity={0.18} strokeWidth={2} isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

export function ReturnsHistogram({ values, height = 200 }: { values: number[]; height?: number }) {
  if (!values.length) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const bins = 20;
  const w = (max - min) / bins || 1;
  const counts = Array.from({ length: bins }, (_, i) => ({ x: min + w * (i + 0.5), n: 0 }));
  for (const v of values) counts[Math.min(bins - 1, Math.floor((v - min) / w))].n++;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={counts} margin={{ top: 8, right: 16, bottom: 0, left: 8 }} barCategoryGap={2}>
        <CartesianGrid stroke={C.grid} vertical={false} />
        <XAxis dataKey="x" {...axisProps} tickFormatter={(v) => usd(v)} minTickGap={30} />
        <YAxis {...axisProps} allowDecimals={false} width={32} />
        <Tooltip {...tooltipProps} labelFormatter={(v) => `P&L near ${usd(Number(v))}`} formatter={(v) => [v, 'Trades']} />
        <Bar dataKey="n" radius={[4, 4, 0, 0]} isAnimationActive={false}>
          {counts.map((c, i) => (
            <Cell key={i} fill={c.x < 0 ? C.neg : C.s1} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** Diverging heatmap: red for losing months, blue for winning, gray near zero. */
export function MonthlyHeatmap({ equity }: { equity: EquityPoint[] }) {
  const m = monthlyReturns(equity);
  const years = [...m.keys()].sort();
  const all = years.flatMap((y) => [...m.get(y)!.values()]);
  const scale = Math.max(0.01, ...all.map(Math.abs));
  const color = (v: number) => {
    const a = Math.min(1, Math.abs(v) / scale);
    return v >= 0
      ? `color-mix(in oklab, var(--div-pos) ${Math.round(a * 100)}%, var(--div-mid))`
      : `color-mix(in oklab, var(--div-neg) ${Math.round(a * 100)}%, var(--div-mid))`;
  };
  return (
    <div className="heatmap">
      <table>
        <thead>
          <tr>
            <th />
            {MONTHS.map((mo) => (
              <th key={mo}>{mo}</th>
            ))}
            <th>Year</th>
          </tr>
        </thead>
        <tbody>
          {years.map((y) => {
            const row = m.get(y)!;
            const yr = [...row.values()].reduce((a, r) => a * (1 + r), 1) - 1;
            return (
              <tr key={y}>
                <th>{y}</th>
                {MONTHS.map((_, i) => {
                  const v = row.get(i);
                  return (
                    <td key={i} style={v == null ? undefined : { background: color(v) }} title={v == null ? '' : `${MONTHS[i]} ${y}: ${pct(v)}`}>
                      {v == null ? '' : pct(v, 1)}
                    </td>
                  );
                })}
                <td className="year">{pct(yr, 1)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function PriceChart({ data, height = 260 }: { data: { t: string; close: number; volume: number }[]; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 8 }}>
        <CartesianGrid stroke={C.grid} vertical={false} />
        <XAxis dataKey="t" {...axisProps} tickFormatter={tickDate} minTickGap={40} />
        <YAxis {...axisProps} domain={['auto', 'auto']} width={56} tickFormatter={(v) => '$' + compact(v)} />
        <Tooltip {...tooltipProps} formatter={(v) => usd(Number(v), 2)} />
        <Line dataKey="close" name="Close" stroke={C.s1} strokeWidth={2} dot={false} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function SmileChart({ data, spot, height = 220 }: { data: { strike: number; call?: number; put?: number }[]; spot: number; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 8 }}>
        <CartesianGrid stroke={C.grid} vertical={false} />
        <XAxis dataKey="strike" type="number" domain={['dataMin', 'dataMax']} {...axisProps} />
        <YAxis {...axisProps} tickFormatter={(v) => pct(v, 0)} domain={['auto', 'auto']} width={44} />
        <Tooltip {...tooltipProps} labelFormatter={(v) => `Strike ${v}`} formatter={(v) => pct(Number(v), 1)} />
        <Legend wrapperStyle={{ fontSize: 12 }} iconType="plainline" />
        <ReferenceLine x={spot} stroke={C.axis} strokeDasharray="3 3" label={{ value: 'Spot', fill: C.ink2, fontSize: 11, position: 'top' }} />
        <Line dataKey="call" name="Call IV" stroke={C.s1} strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line dataKey="put" name="Put IV" stroke={C.s2} strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function OpenInterestChart({ data, spot, height = 220 }: { data: { strike: number; call: number; put: number }[]; spot: number; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 8 }} barGap={2}>
        <CartesianGrid stroke={C.grid} vertical={false} />
        <XAxis dataKey="strike" {...axisProps} minTickGap={20} />
        <YAxis {...axisProps} tickFormatter={(v) => compact(v)} width={44} />
        <Tooltip {...tooltipProps} labelFormatter={(v) => `Strike ${v}`} formatter={(v) => compact(Number(v))} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <ReferenceLine x={nearest(data.map((d) => d.strike), spot)} stroke={C.axis} strokeDasharray="3 3" />
        <Bar dataKey="call" name="Call OI" fill={C.s1} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        <Bar dataKey="put" name="Put OI" fill={C.s2} radius={[4, 4, 0, 0]} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

function nearest(xs: number[], x: number) {
  return xs.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a), xs[0]);
}

export function PayoffChart({ data, spot, height = 240 }: { data: { s: number; expiry: number; today: number }[]; spot: number; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 8 }}>
        <CartesianGrid stroke={C.grid} vertical={false} />
        <XAxis dataKey="s" type="number" domain={['dataMin', 'dataMax']} {...axisProps} tickFormatter={(v) => num(v, 0)} />
        <YAxis {...axisProps} tickFormatter={(v) => usd(v)} width={64} />
        <ReferenceLine y={0} stroke={C.axis} />
        <ReferenceLine x={spot} stroke={C.axis} strokeDasharray="3 3" label={{ value: 'Spot', fill: C.ink2, fontSize: 11, position: 'top' }} />
        <Tooltip {...tooltipProps} labelFormatter={(v) => `Underlying ${num(Number(v), 2)}`} formatter={(v) => usd(Number(v))} />
        <Legend wrapperStyle={{ fontSize: 12 }} iconType="plainline" />
        <Line dataKey="expiry" name="At expiry" stroke={C.s1} strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line dataKey="today" name="Today (model)" stroke={C.s2} strokeWidth={2} strokeDasharray="5 3" dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

/** Up to 3 series of one custom chart, merged by time. */
export function SeriesChart({ series, height = 220 }: { series: Record<string, { t: string; v: number }[]>; height?: number }) {
  const names = Object.keys(series).slice(0, 3);
  const byT = new Map<string, Record<string, number | string>>();
  names.forEach((n) => series[n].forEach((p) => byT.set(p.t, { ...(byT.get(p.t) ?? { t: p.t }), [n]: p.v })));
  const rows = [...byT.values()].sort((a, b) => String(a.t).localeCompare(String(b.t)));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 0, left: 8 }}>
        <CartesianGrid stroke={C.grid} vertical={false} />
        <XAxis dataKey="t" {...axisProps} tickFormatter={tickDate} minTickGap={40} />
        <YAxis {...axisProps} width={56} tickFormatter={(v) => compact(v)} domain={['auto', 'auto']} />
        <Tooltip {...tooltipProps} formatter={(v) => num(Number(v))} />
        {names.length > 1 && <Legend wrapperStyle={{ fontSize: 12 }} iconType="plainline" />}
        {names.map((n, i) => (
          <Line key={n} dataKey={n} name={n} stroke={SERIES[i]} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
