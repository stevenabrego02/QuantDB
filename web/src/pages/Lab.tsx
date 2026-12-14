import { lazy, Suspense, useEffect, useMemo, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { api } from '../api/client';
import { useAsync } from '../components/hooks';
import { Badge, Empty, ErrorBox } from '../components/ui';
import { RunItem } from '../components/RunItem';
import SymbolToggle from '../components/SymbolToggle';
import { useSettings } from '../lib/settings';
import { deleteStrategy, newStrategyFrom, saveStrategy, type Strategy, useStrategies } from '../lib/strategies';
import { templates } from '../lib/templates';

const CodeEditor = lazy(() => import('../components/CodeEditor'));

export default function Lab() {
  const strategies = useStrategies();
  const { id } = useParams();
  const nav = useNavigate();
  const current = strategies.find((s) => s.id === id) ?? strategies[0];
  const [draft, setDraft] = useState<Strategy | null>(current ?? null);
  const [showNew, setShowNew] = useState(false);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const settings = useSettings();
  const datasets = useAsync(() => api().datasets(), [settings.apiUrl]);
  const brokers = useAsync(() => api().brokers(), [settings.apiUrl]);
  const history = useAsync(() => api().listBacktests(), [settings.apiUrl, current?.id]);

  useEffect(() => {
    setDraft(current ?? null);
  }, [current?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const dirty = useMemo(() => draft && current && JSON.stringify({ ...draft, updated_at: '' }) !== JSON.stringify({ ...current, updated_at: '' }), [draft, current]);
  const runsForThis = (history.data ?? []).filter((b) => b.name.startsWith(draft?.name ?? '\u0000')).slice(0, 8);

  if (!draft) {
    return (
      <div className="page">
        <Empty>
          No strategies yet. <button onClick={() => setShowNew(true)}>Create one</button>
        </Empty>
        {showNew && <NewStrategy onClose={() => setShowNew(false)} onCreate={(s) => nav(`/lab/${s.id}`)} />}
      </div>
    );
  }

  const set = <K extends keyof Strategy>(k: K, v: Strategy[K]) => setDraft({ ...draft, [k]: v });
  const save = () => saveStrategy(draft);
  const run = async () => {
    setErr(null);
    setRunning(true);
    try {
      const saved = saveStrategy(draft);
      const stamp = new Date().toLocaleString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
      const { id: btId } = await api().createBacktest({
        name: `${saved.name} · ${stamp}`,
        code: saved.code,
        start: saved.start,
        end: saved.end,
        cash: saved.cash,
        symbols: saved.symbols,
        dataset: saved.dataset,
        fees: saved.fees,
        slippage: saved.slippage,
        broker: saved.broker,
        settlement: saved.settlement,
        margin: saved.margin,
        benchmark: saved.symbols[0],
        parameters: { symbol: saved.symbols[0] ?? 'SPY' },
      });
      nav(`/backtests/${btId}`);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="lab">
      <aside className="lab-list">
        <div className="lab-list-head">
          <h2>Strategies</h2>
          <button className="primary sm" onClick={() => setShowNew(true)}>
            + New
          </button>
        </div>
        <ul>
          {strategies.map((s) => (
            <li key={s.id} className={s.id === draft.id ? 'active' : ''} onClick={() => nav(`/lab/${s.id}`)}>
              <div className="name">{s.name}</div>
              <div className="meta">
                {s.symbols.join(', ')} · {s.start.slice(0, 4)}–{s.end.slice(0, 4)}
              </div>
            </li>
          ))}
        </ul>
      </aside>

      <section className="lab-editor">
        <div className="editor-bar">
          <input className="title-input" value={draft.name} onChange={(e) => set('name', e.target.value)} aria-label="Strategy name" />
          {dirty && <Badge tone="warn">unsaved</Badge>}
          <div className="spacer" />
          <span className="hint">Ctrl+S save · Ctrl+Enter run</span>
          <button onClick={save} disabled={!dirty}>
            Save
          </button>
          <button
            className="danger-ghost"
            onClick={() => {
              if (confirmDelete(draft.name)) {
                deleteStrategy(draft.id);
                nav('/lab');
              }
            }}
          >
            Delete
          </button>
        </div>
        <div className="editor-host">
          <Suspense fallback={<div className="empty">Loading editor…</div>}>
            <CodeEditor value={draft.code} onChange={(v) => set('code', v)} onRun={run} onSave={save} fontSize={settings.editorFontSize} />
          </Suspense>
        </div>
      </section>

      <aside className="lab-run">
        <h2>Backtest</h2>
        <label>
          Underlying
          <SymbolToggle value={draft.symbols[0] ?? 'SPY'} onChange={(s) => set('symbols', [s])} />
        </label>
        <div className="row2">
          <label>
            Start
            <input type="date" value={draft.start} onChange={(e) => set('start', e.target.value)} />
          </label>
          <label>
            End
            <input type="date" value={draft.end} onChange={(e) => set('end', e.target.value)} />
          </label>
        </div>
        <label>
          Starting cash
          <input type="number" min={1000} step={1000} value={draft.cash} onChange={(e) => set('cash', Number(e.target.value))} />
        </label>
        <label>
          Data
          <select value={draft.dataset} onChange={(e) => set('dataset', e.target.value)}>
            {(datasets.data ?? [{ id: 'synthetic', name: 'Synthetic', status: 'ready' }]).map((d) => (
              <option key={d.id} value={d.id} disabled={d.status !== 'ready'}>
                {d.name}
                {d.status !== 'ready' ? ' (not set up)' : ''}
              </option>
            ))}
          </select>
        </label>
        <label title={brokers.data?.find((b) => b.id === draft.broker)?.description}>
          Broker fees
          <select value={draft.broker} onChange={(e) => set('broker', e.target.value)}>
            {(brokers.data ?? [{ id: 'schwab', description: '' }]).map((b) => (
              <option key={b.id} value={b.id}>
                {BROKER_NAMES[b.id] ?? b.id}
              </option>
            ))}
          </select>
        </label>
        <label>
          At expiry
          <select value={draft.settlement} onChange={(e) => set('settlement', e.target.value as Strategy['settlement'])}>
            <option value="close">Close on expiry day</option>
            <option value="physical">Exercise and assign</option>
            <option value="cash">Cash-settle</option>
          </select>
        </label>
        <label title="Portfolio margin is an approximation of the broker's risk-based rules">
          Margin
          <select value={draft.margin} onChange={(e) => set('margin', e.target.value as Strategy['margin'])}>
            <option value="cash">Cash (default)</option>
            <option value="portfolio">Portfolio margin (approx.)</option>
          </select>
        </label>
        <div className="row2">
          <label title="Leave empty to use the broker's fee schedule">
            Fee override
            <input
              type="number"
              min={0}
              step={0.05}
              placeholder="Broker's"
              value={draft.fees ?? ''}
              onChange={(e) => set('fees', e.target.value === '' ? null : Number(e.target.value))}
            />
          </label>
          <label title="0 fills at the mid price, 1 fills at the far side of the bid-ask spread">
            Slippage
            <input type="number" min={0} max={1} step={0.1} value={draft.slippage} onChange={(e) => set('slippage', Number(e.target.value))} />
          </label>
        </div>
        <p className="note">Dates and cash here override the ones in initialize(). The underlying is passed as the "symbol" parameter (read it with get_parameter).</p>
        <button className="primary block" onClick={run} disabled={running}>
          {running ? 'Starting…' : '▶ Run backtest'}
        </button>
        {err && <ErrorBox>{err}</ErrorBox>}

        <h3 className="mt">Recent runs</h3>
        {runsForThis.length === 0 ? (
          <p className="note">No runs of this strategy yet.</p>
        ) : (
          <ul className="run-list">
            {runsForThis.map((b) => (
              <RunItem key={b.id} b={b} onClick={() => nav(`/backtests/${b.id}`)} />
            ))}
          </ul>
        )}
      </aside>

      {showNew && <NewStrategy onClose={() => setShowNew(false)} onCreate={(s) => nav(`/lab/${s.id}`)} />}
    </div>
  );
}

const BROKER_NAMES: Record<string, string> = {
  schwab: 'Charles Schwab',
  ibkr: 'Interactive Brokers',
  tastytrade: 'tastytrade',
  zero: 'No fees',
};

function confirmDelete(name: string) {
  // A browser confirm keeps this simple; swap for a styled dialog later.
  return window.confirm(`Delete strategy "${name}"? This can't be undone.`);
}

function NewStrategy({ onClose, onCreate }: { onClose: () => void; onCreate: (s: Strategy) => void }) {
  const [name, setName] = useState('');
  const [tpl, setTpl] = useState(templates[0].id);
  const t = templates.find((x) => x.id === tpl)!;
  return (
    <div className="modal-back" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="New strategy">
        <h2>New strategy</h2>
        <label>
          Name
          <input autoFocus value={name} placeholder={t.name} onChange={(e) => setName(e.target.value)} />
        </label>
        <div className="tpl-grid">
          {templates.map((x) => (
            <button key={x.id} className={x.id === tpl ? 'tpl active' : 'tpl'} onClick={() => setTpl(x.id)}>
              <strong>{x.name}</strong>
              <span>{x.description}</span>
            </button>
          ))}
        </div>
        <div className="modal-actions">
          <button onClick={onClose}>Cancel</button>
          <button
            className="primary"
            onClick={() => {
              const s = saveStrategy(newStrategyFrom(name.trim() || t.name, t.code));
              onClose();
              onCreate(s);
            }}
          >
            Create
          </button>
        </div>
      </div>
    </div>
  );
}
