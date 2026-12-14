import { lazy, Suspense } from 'react';
import { NavLink, Route, Routes } from 'react-router-dom';
import { api } from './api/client';
import { useAsync } from './components/hooks';
import { useSettings } from './lib/settings';
import Home from './pages/Home';
import Backtests from './pages/Backtests';
import BacktestResult from './pages/BacktestResult';
import OptionChain from './pages/OptionChain';
import DataBrowser from './pages/DataBrowser';
import Settings from './pages/Settings';

const Lab = lazy(() => import('./pages/Lab'));

const NAV = [
  { to: '/', label: 'Home', icon: '⌂', end: true },
  { to: '/lab', label: 'Strategy Lab', icon: '✎' },
  { to: '/backtests', label: 'Backtests', icon: '▤' },
  { to: '/chain', label: 'Option chain', icon: '⛓' },
  { to: '/data', label: 'Data', icon: '◫' },
  { to: '/settings', label: 'Settings', icon: '⚙' },
];

export default function App() {
  const settings = useSettings();
  const info = useAsync(() => api().info(), [settings.apiUrl]);
  const stub = !settings.apiUrl.trim();
  return (
    <div className="shell">
      <nav className="side">
        <div className="brand">
          <span className="logo">Q</span> QuantDB
        </div>
        {NAV.map((n) => (
          <NavLink key={n.to} to={n.to} end={n.end} className={({ isActive }) => (isActive ? 'nav active' : 'nav')}>
            <span className="ico">{n.icon}</span> {n.label}
          </NavLink>
        ))}
        <div className="grow" />
        <NavLink to="/settings" className={`conn ${stub ? 'stub' : info.error ? 'down' : 'up'}`} title={info.error ?? info.data?.engine}>
          <span className="dot" />
          {stub ? 'Stub data' : info.error ? 'Engine offline' : 'Engine connected'}
        </NavLink>
      </nav>
      <main className="main">
        {stub && (
          <div className="banner">
            Showing synthetic data from the built-in stub. Connect the Python engine in <NavLink to="/settings">Settings</NavLink>.
          </div>
        )}
        <Suspense fallback={<div className="page">Loading…</div>}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/lab" element={<Lab />} />
            <Route path="/lab/:id" element={<Lab />} />
            <Route path="/backtests" element={<Backtests />} />
            <Route path="/backtests/:id" element={<BacktestResult />} />
            <Route path="/chain" element={<OptionChain />} />
            <Route path="/data" element={<DataBrowser />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<div className="page">Page not found.</div>} />
          </Routes>
        </Suspense>
      </main>
    </div>
  );
}
