import { useState } from 'react';
import { api } from '../api/client';
import { Panel } from '../components/ui';
import { saveSettings, useSettings } from '../lib/settings';

export default function Settings() {
  const s = useSettings();
  const [url, setUrl] = useState(s.apiUrl);
  const [test, setTest] = useState<string | null>(null);
  return (
    <div className="page narrow">
      <div className="page-head">
        <h1>Settings</h1>
      </div>
      <Panel title="Engine connection">
        <p className="note">
          Leave this empty to use the built-in stub, which makes up synthetic data in your browser. To use the real engine, run{' '}
          <code>python -m quantdb serve</code> and enter <code>http://127.0.0.1:8000</code> (or <code>/</code> when the UI is served by the
          dev proxy).
        </p>
        <div className="toolbar">
          <input className="grow" placeholder="Stub (no server)" value={url} onChange={(e) => setUrl(e.target.value)} aria-label="Engine URL" />
          <button
            className="primary"
            onClick={async () => {
              saveSettings({ apiUrl: url });
              setTest('Checking…');
              try {
                const info = await api().info();
                setTest(`✓ Connected: ${info.engine} ${info.version}`);
              } catch (e) {
                setTest(`✕ ${(e as Error).message}`);
              }
            }}
          >
            Save and test
          </button>
        </div>
        {test && <p className="note">{test}</p>}
      </Panel>
      <Panel title="Defaults">
        <div className="form-grid">
          <label>
            Risk-free rate (for the position builder)
            <input type="number" step={0.005} value={s.riskFreeRate} onChange={(e) => saveSettings({ riskFreeRate: Number(e.target.value) })} />
          </label>
          <label>
            Editor font size
            <input type="number" min={10} max={22} value={s.editorFontSize} onChange={(e) => saveSettings({ editorFontSize: Number(e.target.value) })} />
          </label>
        </div>
      </Panel>
      <Panel title="Local data">
        <p className="note">Strategies and stub backtests are saved in this browser's local storage.</p>
        <button
          className="danger-ghost"
          onClick={() => {
            if (window.confirm('Remove all saved strategies, stub backtests and settings from this browser?')) {
              Object.keys(localStorage)
                .filter((k) => k.startsWith('quantdb.'))
                .forEach((k) => localStorage.removeItem(k));
              location.reload();
            }
          }}
        >
          Reset local data
        </button>
      </Panel>
    </div>
  );
}
