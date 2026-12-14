import { lazy, Suspense, useMemo, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { api } from '../api/client';
import type { Backtest, Order, Trade } from '../api/types';
import { DrawdownChart, EquityChart, GreekChart, SeriesChart, MonthlyHeatmap, ReturnsHistogram } from '../components/charts';
import { useAsync, useInterval } from '../components/hooks';
import { DataTable, Empty, ErrorBox, Panel, Progress, Stat, Tabs, type Column } from '../components/ui';
import { dateTime, download, num, pct, shortDate, toCsv, usd } from '../lib/format';
import { useSettings } from '../lib/settings';
import { StatusBadge } from '../components/RunItem';

const CodeEditor = lazy(() => import('../components/CodeEditor'));

type TabId = 'overview' | 'trades' | 'orders' | 'greeks' | 'charts' | 'logs' | 'code';

export default function BacktestResult() {
  const { id = '' } = useParams();
  const settings = useSettings();
  const nav = useNavigate();
  const bt = useAsync(() => api().getBacktest(id), [id, settings.apiUrl]);
  const [tab, setTab] = useState<TabId>('overview');
  const live = bt.data?.status === 'running' || bt.data?.status === 'queued';
  useInterval(
    () => api().getBacktest(id).then(bt.setData).catch(() => undefined),
    700,
    live,
  );

  if (bt.error) return <div className="page"><ErrorBox>{bt.error}</ErrorBox></div>;
  if (!bt.data) return <div className="page"><Empty>Loading…</Empty></div>;
  const b = bt.data;

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <div className="crumbs">
            <Link to="/backtests">Backtests</Link> /
          </div>
          <h1>{b.name}</h1>
          <div className="sub">
            <StatusBadge status={b.status} /> {b.request.symbols.length > 0 && `${b.request.symbols.join(', ')} · `}{b.start} → {b.end} · {b.dataset} data{b.request.broker ? ` · ${b.request.broker} fees` : ''}
            {b.request.settlement ? ` · ${b.request.settlement === 'close' ? 'closed before expiry' : b.request.settlement + ' settlement'}` : ''} · started{' '}
            {dateTime(b.created_at)}
          </div>
        </div>
        <div className="spacer" />
        {live && (
          <button onClick={() => api().cancelBacktest(b.id).then(bt.reload)}>Stop</button>
        )}
        {!live && (
          <>
            {settings.apiUrl.trim() && (
              <a className="button" href={`${settings.apiUrl.trim().replace(/\/$/, '')}/api/backtests/${b.id}/report`} target="_blank" rel="noreferrer">
                HTML report ↗
              </a>
            )}
            <button onClick={() => download(`${b.id}.json`, JSON.stringify(b, null, 2), 'application/json')}>Export JSON</button>
            <button
              className="danger-ghost"
              onClick={() => {
                if (window.confirm('Delete this backtest?')) api().deleteBacktest(b.id).then(() => nav('/backtests'));
              }}
            >
              Delete
            </button>
          </>
        )}
      </div>

      {live && (
        <Panel title={`Running… ${Math.round(b.progress * 100)}%`}>
          <Progress value={b.progress} />
          <LogView logs={b.logs} />
        </Panel>
      )}
      {b.status === 'failed' && (
        <ErrorBox>
          <strong>Backtest failed.</strong> {b.error}
          {b.traceback && (
            <details>
              <summary>Traceback</summary>
              <pre className="logs">{b.traceback}</pre>
            </details>
          )}
        </ErrorBox>
      )}
      {b.status === 'completed' && b.stats && (
        <>
          <Kpis b={b} />
          <Tabs<TabId>
            value={tab}
            onChange={setTab}
            tabs={[
              { id: 'overview', label: 'Overview' },
              { id: 'trades', label: `Trades (${b.trades.length})` },
              { id: 'orders', label: `Orders (${b.orders.length})` },
              { id: 'greeks', label: 'Greeks exposure' },
              ...(Object.keys(b.charts ?? {}).length ? [{ id: 'charts' as TabId, label: 'Custom charts' }] : []),
              { id: 'logs', label: `Logs (${b.logs.length})` },
              { id: 'code', label: 'Code' },
            ]}
          />
          {tab === 'overview' && <Overview b={b} />}
          {tab === 'trades' && <Trades b={b} />}
          {tab === 'orders' && <Orders b={b} />}
          {tab === 'greeks' && <Greeks b={b} />}
          {tab === 'charts' && <CustomCharts b={b} />}
          {tab === 'logs' && (
            <Panel>
              <LogView logs={b.logs} filterable />
            </Panel>
          )}
          {tab === 'code' && (
            <Panel title="Code as it ran" actions={<span className="note">Read-only snapshot</span>}>
              <div style={{ height: 520 }}>
                <Suspense fallback={<Empty>Loading editor…</Empty>}>
                  <CodeEditor value={b.request.code} readOnly />
                </Suspense>
              </div>
            </Panel>
          )}
        </>
      )}
    </div>
  );
}

function Kpis({ b }: { b: Backtest }) {
  const s = b.stats!;
  const tone = (v: number) => (v >= 0 ? 'pos' : 'neg');
  return (
    <div className="kpis">
      <Stat label="Total return" value={pct(s.total_return)} tone={tone(s.total_return)} hint={`Benchmark ${pct(s.benchmark_return)}`} />
      <Stat label="CAGR" value={pct(s.cagr)} tone={tone(s.cagr)} />
      <Stat label="Sharpe" value={num(s.sharpe)} hint="Annualized, net of the risk-free rate" />
      <Stat label="Sortino" value={num(s.sortino)} />
      <Stat label="Max drawdown" value={pct(s.max_drawdown)} tone="neg" />
      <Stat label="Volatility" value={pct(s.volatility)} />
      <Stat label="Win rate" value={pct(s.win_rate, 1)} />
      <Stat label="Profit factor" value={Number.isFinite(s.profit_factor) ? num(s.profit_factor) : '∞'} />
      <Stat label="Trades" value={s.trades} />
      <Stat label="Fees" value={usd(s.fees)} />
      <Stat label="Final equity" value={usd(s.final_equity)} />
      <Stat label="Benchmark" value={pct(s.benchmark_return)} tone={tone(s.benchmark_return)} />
    </div>
  );
}

function Overview({ b }: { b: Backtest }) {
  return (
    <div className="grid2">
      <Panel title="Equity" className="span2">
        <EquityChart data={b.equity} />
      </Panel>
      <Panel title="Drawdown" className="span2">
        <DrawdownChart data={b.equity} />
      </Panel>
      <Panel title="Monthly returns">
        <MonthlyHeatmap equity={b.equity} />
      </Panel>
      <Panel title="Trade P&L distribution">
        <ReturnsHistogram values={b.trades.map((t) => t.pnl)} />
      </Panel>
    </div>
  );
}

function Trades({ b }: { b: Backtest }) {
  const [filter, setFilter] = useState('');
  const cols: Column<Trade>[] = [
    { key: 'symbol', label: 'Position' },
    { key: 'entry_time', label: 'Opened', render: (t) => shortDate(t.entry_time) },
    { key: 'exit_time', label: 'Closed', render: (t) => (t.exit_time ? shortDate(t.exit_time) : 'open') },
    {
      key: 'days',
      label: 'Days',
      align: 'right',
      value: (t) => (t.exit_time ? (Date.parse(t.exit_time) - Date.parse(t.entry_time)) / 864e5 : 0),
      render: (t) => (t.exit_time ? Math.round((Date.parse(t.exit_time) - Date.parse(t.entry_time)) / 864e5) : '—'),
    },
    { key: 'pnl', label: 'P&L', align: 'right', render: (t) => <span className={t.pnl >= 0 ? 'pos' : 'neg'}>{usd(t.pnl, 2)}</span> },
    { key: 'fees', label: 'Fees', align: 'right', render: (t) => usd(t.fees, 2) },
    { key: 'tag', label: 'Exit reason' },
  ];
  return (
    <Panel
      title="Closed trades"
      actions={
        <>
          <input className="search" placeholder="Filter…" value={filter} onChange={(e) => setFilter(e.target.value)} />
          <button onClick={() => download(`${b.id}-trades.csv`, toCsv(b.trades as unknown as Record<string, unknown>[]))}>Download CSV</button>
        </>
      }
    >
      <DataTable rows={b.trades} columns={cols} rowKey={(_, i) => String(i)} filter={filter} />
    </Panel>
  );
}

function Orders({ b }: { b: Backtest }) {
  const [filter, setFilter] = useState('');
  const [open, setOpen] = useState<number | null>(null);
  const cols: Column<Order>[] = [
    { key: 'id', label: '#', align: 'right' },
    { key: 'time', label: 'Time', render: (o) => o.time.replace('T', ' ').slice(0, 16) },
    { key: 'type', label: 'Type' },
    { key: 'status', label: 'Status' },
    {
      key: 'legs',
      label: 'Legs',
      value: (o) => o.legs.length,
      render: (o) =>
        open === o.id ? (
          <div className="legs">
            {o.legs.map((l, i) => (
              <div key={i} className="mono">
                {l.quantity > 0 ? '+' : ''}
                {l.quantity} {l.symbol} @ {num(l.price)}
              </div>
            ))}
          </div>
        ) : (
          <span className="link">{o.legs.length} legs ▸</span>
        ),
    },
    { key: 'fee', label: 'Fee', align: 'right', render: (o) => usd(o.fee, 2) },
    { key: 'tag', label: 'Tag' },
  ];
  const flat = useMemo(
    () => b.orders.flatMap((o) => o.legs.map((l) => ({ order: o.id, time: o.time, type: o.type, status: o.status, tag: o.tag, ...l }))),
    [b.orders],
  );
  return (
    <Panel
      title="Orders"
      actions={
        <>
          <input className="search" placeholder="Filter…" value={filter} onChange={(e) => setFilter(e.target.value)} />
          <button onClick={() => download(`${b.id}-orders.csv`, toCsv(flat))}>Download CSV</button>
        </>
      }
    >
      <DataTable rows={b.orders} columns={cols} rowKey={(o) => String(o.id)} filter={filter} onRowClick={(o) => setOpen(open === o.id ? null : o.id)} />
    </Panel>
  );
}

function Greeks({ b }: { b: Backtest }) {
  const last = b.greeks.filter((g) => g.delta || g.theta).at(-1);
  return (
    <>
      <p className="note">
        Portfolio Greeks each day, in dollar-per-unit terms summed over all option legs. Delta is in share-equivalents; theta is dollars per day;
        vega is dollars per 1 vol point.
      </p>
      <div className="grid2">
        <Panel title={`Delta${last ? ` · last ${num(last.delta)}` : ''}`}>
          <GreekChart data={b.greeks} k="delta" label="Delta" />
        </Panel>
        <Panel title={`Gamma${last ? ` · last ${num(last.gamma, 3)}` : ''}`}>
          <GreekChart data={b.greeks} k="gamma" label="Gamma" />
        </Panel>
        <Panel title={`Theta${last ? ` · last ${usd(last.theta)}/day` : ''}`}>
          <GreekChart data={b.greeks} k="theta" label="Theta" />
        </Panel>
        <Panel title={`Vega${last ? ` · last ${usd(last.vega)}` : ''}`}>
          <GreekChart data={b.greeks} k="vega" label="Vega" />
        </Panel>
      </div>
    </>
  );
}

function LogView({ logs, filterable }: { logs: Backtest['logs']; filterable?: boolean }) {
  const [level, setLevel] = useState<string>('all');
  const [q, setQ] = useState('');
  const shown = logs.filter((l) => (level === 'all' || l.level === level) && (!q || l.msg.toLowerCase().includes(q.toLowerCase())));
  return (
    <div>
      {filterable && (
        <div className="toolbar">
          <select value={level} onChange={(e) => setLevel(e.target.value)} aria-label="Log level">
            <option value="all">All levels</option>
            <option value="info">Info</option>
            <option value="warn">Warnings</option>
            <option value="error">Errors</option>
            <option value="debug">Debug</option>
          </select>
          <input className="search" placeholder="Search logs…" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
      )}
      <pre className="logs">
        {shown.map((l, i) => (
          <div key={i} className={`log ${l.level}`}>
            <span className="t">{l.t.slice(0, 10)}</span> <span className="lv">{l.level.toUpperCase().padEnd(5)}</span> {l.msg}
          </div>
        ))}
      </pre>
    </div>
  );
}

/** Series the strategy recorded with self.plot(chart, series, value). One panel per chart. */
function CustomCharts({ b }: { b: Backtest }) {
  return (
    <div className="grid2">
      {Object.entries(b.charts ?? {}).map(([name, series]) => (
        <Panel key={name} title={name}>
          <SeriesChart series={series} />
        </Panel>
      ))}
    </div>
  );
}
