import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';
import type { Bar, Dataset } from '../api/types';
import { PriceChart } from '../components/charts';
import { useAsync } from '../components/hooks';
import { Badge, DataTable, Empty, ErrorBox, Panel, Stat, type Column } from '../components/ui';
import { compact, download, num, pct, toCsv, usd } from '../lib/format';
import { useSettings } from '../lib/settings';

const statusTone: Record<Dataset['status'], string> = { ready: 'good', not_configured: 'muted', syncing: 'info', error: 'bad' };
const statusLabel: Record<Dataset['status'], string> = { ready: '✓ ready', not_configured: 'not set up', syncing: '◌ syncing', error: '✕ error' };

export default function DataBrowser() {
  const settings = useSettings();
  const datasets = useAsync(() => api().datasets(), [settings.apiUrl]);
  const [ds, setDs] = useState('synthetic');
  const [q, setQ] = useState('');
  const symbols = useAsync(() => api().symbols(q), [q, settings.apiUrl]);
  const [sym, setSym] = useState('SPY');
  const [start, setStart] = useState('2023-01-01');
  const [end, setEnd] = useState('2024-12-31');
  const bars = useAsync(() => api().bars(sym, start, end, ds), [sym, start, end, ds, settings.apiUrl]);

  const summary = useMemo(() => {
    const b = bars.data;
    if (!b || b.length < 2) return null;
    const rets = b.slice(1).map((x, i) => Math.log(x.close / b[i].close));
    const m = rets.reduce((a, r) => a + r, 0) / rets.length;
    const vol = Math.sqrt(rets.reduce((a, r) => a + (r - m) ** 2, 0) / (rets.length - 1)) * Math.sqrt(252);
    return {
      first: b[0].close,
      last: b[b.length - 1].close,
      ret: b[b.length - 1].close / b[0].close - 1,
      vol,
      hi: Math.max(...b.map((x) => x.high)),
      lo: Math.min(...b.map((x) => x.low)),
    };
  }, [bars.data]);

  const cols: Column<Bar>[] = [
    { key: 't', label: 'Date' },
    { key: 'open', label: 'Open', align: 'right', render: (b) => num(b.open) },
    { key: 'high', label: 'High', align: 'right', render: (b) => num(b.high) },
    { key: 'low', label: 'Low', align: 'right', render: (b) => num(b.low) },
    { key: 'close', label: 'Close', align: 'right', render: (b) => num(b.close) },
    { key: 'volume', label: 'Volume', align: 'right', render: (b) => compact(b.volume) },
  ];

  return (
    <div className="page">
      <div className="page-head">
        <h1>Data</h1>
      </div>
      {datasets.error && <ErrorBox>{datasets.error}</ErrorBox>}
      <div className="ds-grid">
        {datasets.data?.map((d) => (
          <button key={d.id} className={`ds-card ${d.id === ds ? 'active' : ''}`} onClick={() => setDs(d.id)}>
            <div className="ds-top">
              <strong>{d.name}</strong>
              <Badge tone={statusTone[d.status]}>{statusLabel[d.status]}</Badge>
            </div>
            <p>{d.description}</p>
            <div className="ds-meta">
              <span>{d.kind}</span>
              {d.start && (
                <span>
                  {d.start} → {d.end ?? 'today'}
                </span>
              )}
              {d.symbols > 0 && <span>{compact(d.symbols)} symbols</span>}
            </div>
            {d.notes && <p className="note">{d.notes}</p>}
            {d.source.startsWith('http') && (
              <a href={d.source} target="_blank" rel="noreferrer" onClick={(e) => e.stopPropagation()}>
                Source ↗
              </a>
            )}
          </button>
        ))}
      </div>

      <div className="data-split">
        <Panel title="Symbols">
          <input className="search block" placeholder="Search symbols…" value={q} onChange={(e) => setQ(e.target.value)} />
          <ul className="sym-list">
            {symbols.data?.map((s) => (
              <li key={s.symbol} className={s.symbol === sym ? 'active' : ''} onClick={() => setSym(s.symbol)}>
                <strong>{s.symbol}</strong> <span className="dim">{s.name}</span>
                {s.has_options && <Badge tone="info">options</Badge>}
              </li>
            ))}
            {symbols.data?.length === 0 && <li className="dim">No matches</li>}
          </ul>
        </Panel>

        <div className="data-main">
          <Panel
            title={`${sym} daily bars`}
            actions={
              <div className="toolbar">
                <input type="date" value={start} onChange={(e) => setStart(e.target.value)} aria-label="Start" />
                <input type="date" value={end} onChange={(e) => setEnd(e.target.value)} aria-label="End" />
                <Link className="button" to={`/chain?symbol=${sym}&date=${end}`}>
                  Open chain on {end}
                </Link>
                {bars.data && (
                  <button onClick={() => download(`${sym}-${start}-${end}.csv`, toCsv(bars.data as unknown as Record<string, unknown>[]))}>
                    Download CSV
                  </button>
                )}
              </div>
            }
          >
            {bars.error && <ErrorBox>{bars.error}</ErrorBox>}
            {summary && (
              <div className="kpis small">
                <Stat label="First close" value={usd(summary.first, 2)} />
                <Stat label="Last close" value={usd(summary.last, 2)} />
                <Stat label="Change" value={pct(summary.ret)} tone={summary.ret >= 0 ? 'pos' : 'neg'} />
                <Stat label="Realized vol" value={pct(summary.vol, 1)} />
                <Stat label="High" value={usd(summary.hi, 2)} />
                <Stat label="Low" value={usd(summary.lo, 2)} />
              </div>
            )}
            {bars.data && bars.data.length > 0 ? <PriceChart data={bars.data} /> : !bars.loading && <Empty>No bars for this range.</Empty>}
          </Panel>
          {bars.data && bars.data.length > 0 && (
            <Panel title={`${bars.data.length} rows`}>
              <DataTable rows={[...bars.data].reverse()} columns={cols} rowKey={(b) => b.t} pageSize={25} />
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
