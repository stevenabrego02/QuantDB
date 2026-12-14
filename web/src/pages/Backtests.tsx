import { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { api } from '../api/client';
import type { Backtest, BacktestSummary } from '../api/types';
import { CompareChart } from '../components/charts';
import { useAsync, useInterval } from '../components/hooks';
import { DataTable, Empty, ErrorBox, Panel, type Column } from '../components/ui';
import { dateTime, num, pct, usd } from '../lib/format';
import { useSettings } from '../lib/settings';
import { StatusBadge } from '../components/RunItem';

export default function Backtests() {
  const settings = useSettings();
  const nav = useNavigate();
  const list = useAsync(() => api().listBacktests(), [settings.apiUrl]);
  const [selected, setSelected] = useState<string[]>([]);
  const [filter, setFilter] = useState('');
  const anyRunning = (list.data ?? []).some((b) => b.status === 'running' || b.status === 'queued');
  useInterval(list.reload, 1500, anyRunning);

  const toggle = (id: string) =>
    setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : s.length >= 3 ? [...s.slice(1), id] : [...s, id]));

  const columns: Column<BacktestSummary>[] = [
    {
      key: 'sel',
      label: '',
      render: (b) => (
        <input
          type="checkbox"
          aria-label={`Compare ${b.name}`}
          checked={selected.includes(b.id)}
          disabled={b.status !== 'completed'}
          onClick={(e) => e.stopPropagation()}
          onChange={() => toggle(b.id)}
        />
      ),
    },
    { key: 'name', label: 'Name' },
    { key: 'status', label: 'Status', render: (b) => <StatusBadge status={b.status} /> },
    { key: 'period', label: 'Period', value: (b) => b.start, render: (b) => `${b.start} → ${b.end}` },
    { key: 'dataset', label: 'Data' },
    { key: 'ret', label: 'Return', align: 'right', value: (b) => b.stats?.total_return ?? -Infinity, render: (b) => fmt(b.stats?.total_return, pct, true) },
    { key: 'sharpe', label: 'Sharpe', align: 'right', value: (b) => b.stats?.sharpe ?? -Infinity, render: (b) => fmt(b.stats?.sharpe, (v) => num(v)) },
    { key: 'dd', label: 'Max DD', align: 'right', value: (b) => b.stats?.max_drawdown ?? -Infinity, render: (b) => fmt(b.stats?.max_drawdown, pct) },
    { key: 'created', label: 'Created', value: (b) => b.created_at, render: (b) => dateTime(b.created_at) },
  ];

  return (
    <div className="page">
      <div className="page-head">
        <h1>Backtests</h1>
        <div className="spacer" />
        <input className="search" placeholder="Filter…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <button onClick={() => nav('/lab')}>+ New backtest</button>
      </div>
      {list.error && <ErrorBox>Couldn't load backtests: {list.error}</ErrorBox>}
      {selected.length > 0 && <Compare ids={selected} onClear={() => setSelected([])} />}
      {list.data && list.data.length === 0 ? (
        <Empty>No backtests yet. Open the Strategy Lab and press Run.</Empty>
      ) : (
        <Panel title="History" actions={<span className="note">Tick up to 3 completed runs to compare them</span>}>
          <DataTable rows={list.data ?? []} columns={columns} rowKey={(b) => b.id} onRowClick={(b) => nav(`/backtests/${b.id}`)} filter={filter} />
        </Panel>
      )}
    </div>
  );
}

function fmt(v: number | undefined, f: (v: number) => string, colored = false) {
  if (v == null) return '—';
  return colored ? <span className={v >= 0 ? 'pos' : 'neg'}>{f(v)}</span> : f(v);
}

function Compare({ ids, onClear }: { ids: string[]; onClear: () => void }) {
  const runs = useAsync(() => Promise.all(ids.map((id) => api().getBacktest(id))), [ids.join()]);
  const rows = useMemo(() => {
    const keys: [string, (b: Backtest) => string][] = [
      ['Total return', (b) => pct(b.stats!.total_return)],
      ['CAGR', (b) => pct(b.stats!.cagr)],
      ['Sharpe', (b) => num(b.stats!.sharpe)],
      ['Sortino', (b) => num(b.stats!.sortino)],
      ['Max drawdown', (b) => pct(b.stats!.max_drawdown)],
      ['Volatility', (b) => pct(b.stats!.volatility)],
      ['Win rate', (b) => pct(b.stats!.win_rate, 1)],
      ['Profit factor', (b) => num(b.stats!.profit_factor)],
      ['Trades', (b) => String(b.stats!.trades)],
      ['Fees', (b) => usd(b.stats!.fees)],
      ['Final equity', (b) => usd(b.stats!.final_equity)],
    ];
    return keys;
  }, []);
  return (
    <Panel title="Compare" actions={<button onClick={onClear}>Clear</button>}>
      {runs.error && <ErrorBox>{runs.error}</ErrorBox>}
      {runs.data && (
        <div className="compare">
          <div>
            <p className="note">Equity indexed to 100 at each run's start</p>
            <CompareChart runs={runs.data.map((b) => ({ name: b.name, data: b.equity }))} />
          </div>
          <table className="table compact">
            <thead>
              <tr>
                <th />
                {runs.data.map((b, i) => (
                  <th key={b.id} className="r">
                    <span className="swatch" style={{ background: `var(--series-${i + 1})` }} /> {b.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map(([label, f]) => (
                <tr key={label}>
                  <td>{label}</td>
                  {runs.data!.map((b) => (
                    <td key={b.id} className="r num">
                      {b.stats ? f(b) : '—'}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}
