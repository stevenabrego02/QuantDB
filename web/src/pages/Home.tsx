import { Link, useNavigate } from 'react-router-dom';
import { api } from '../api/client';
import { useAsync } from '../components/hooks';
import { Empty, Panel } from '../components/ui';
import { useSettings } from '../lib/settings';
import { useStrategies } from '../lib/strategies';
import { RunItem } from '../components/RunItem';

export default function Home() {
  const settings = useSettings();
  const nav = useNavigate();
  const strategies = useStrategies();
  const runs = useAsync(() => api().listBacktests(), [settings.apiUrl]);
  return (
    <div className="page">
      <div className="page-head">
        <h1>QuantDB</h1>
        <span className="sub">Free options research and backtesting</span>
      </div>
      <div className="quick">
        <Link to="/lab" className="quick-card">
          <strong>Strategy Lab</strong>
          <span>Write a strategy in Python and run a backtest</span>
        </Link>
        <Link to="/chain" className="quick-card">
          <strong>Option chain</strong>
          <span>Browse historical chains, IV smile and build positions</span>
        </Link>
        <Link to="/data" className="quick-card">
          <strong>Data</strong>
          <span>See datasets, symbols and price history</span>
        </Link>
        <Link to="/backtests" className="quick-card">
          <strong>Backtests</strong>
          <span>Review and compare past runs</span>
        </Link>
      </div>
      <div className="grid2">
        <Panel title="Recent backtests">
          {runs.data?.length ? (
            <ul className="run-list">
              {runs.data.slice(0, 8).map((b) => (
                <RunItem key={b.id} b={b} full onClick={() => nav(`/backtests/${b.id}`)} />
              ))}
            </ul>
          ) : (
            <Empty>No backtests yet.</Empty>
          )}
        </Panel>
        <Panel title="Strategies">
          <ul className="run-list">
            {strategies.map((s) => (
              <li key={s.id} className="clickable" onClick={() => nav(`/lab/${s.id}`)}>
                <div className="name">{s.name}</div>
                <div className="meta">
                  {s.symbols.join(', ')} · {s.start} → {s.end}
                </div>
              </li>
            ))}
          </ul>
        </Panel>
      </div>
    </div>
  );
}
