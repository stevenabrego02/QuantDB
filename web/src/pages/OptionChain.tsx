import { cloneElement, useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { api } from '../api/client';
import type { OptionChain as Chain, OptionQuote } from '../api/types';
import { OpenInterestChart, PayoffChart, SmileChart } from '../components/charts';
import { useAsync } from '../components/hooks';
import { Badge, Empty, ErrorBox, Panel, Stat, Tabs } from '../components/ui';
import { blackScholes } from '../lib/blackscholes';
import { compact, num, pct, usd } from '../lib/format';
import { useSettings } from '../lib/settings';

interface Leg {
  q: OptionQuote;
  qty: number; // + long, - short (contracts)
  price: number; // fill price assumed
}

type Side = 'both' | 'call' | 'put';
type ChartTab = 'smile' | 'oi';

export default function OptionChain() {
  const settings = useSettings();
  const [params, setParams] = useSearchParams();
  const symbol = params.get('symbol') ?? 'SPY';
  const date = params.get('date') ?? '2024-06-14';
  const [expiry, setExpiry] = useState<string | null>(params.get('expiry'));
  const [symInput, setSymInput] = useState(symbol);
  const [range, setRange] = useState(10);
  const [side, setSide] = useState<Side>('both');
  const [showGreeks, setShowGreeks] = useState(true);
  const [legs, setLegs] = useState<Leg[]>([]);
  const [chartTab, setChartTab] = useState<ChartTab>('smile');

  const symbols = useAsync(() => api().symbols(''), [settings.apiUrl]);
  const expiries = useAsync(() => api().expiries(symbol, date), [symbol, date, settings.apiUrl]);
  useEffect(() => {
    if (expiries.data?.length && (!expiry || !expiries.data.includes(expiry))) {
      // default to the expiry nearest 30 days out
      const target = Date.parse(date) + 30 * 864e5;
      setExpiry(expiries.data.reduce((a, b) => (Math.abs(Date.parse(b) - target) < Math.abs(Date.parse(a) - target) ? b : a)));
    }
  }, [expiries.data]); // eslint-disable-line react-hooks/exhaustive-deps
  const chain = useAsync(() => (expiry ? api().chain(symbol, date, expiry) : Promise.resolve(null)), [symbol, date, expiry, settings.apiUrl]);

  const update = (patch: Record<string, string>) => {
    const next = new URLSearchParams(params);
    Object.entries(patch).forEach(([k, v]) => next.set(k, v));
    setParams(next, { replace: true });
  };

  const addLeg = (q: OptionQuote, qty: number) => {
    setLegs((ls) => {
      const i = ls.findIndex((l) => l.q.contract === q.contract);
      if (i >= 0) {
        const next = [...ls];
        next[i] = { ...next[i], qty: next[i].qty + qty };
        return next.filter((l) => l.qty !== 0);
      }
      return [...ls, { q, qty, price: qty > 0 ? q.ask : q.bid }];
    });
  };

  return (
    <div className="page">
      <div className="page-head">
        <h1>Option chain</h1>
        <div className="spacer" />
        <form
          className="toolbar"
          onSubmit={(e) => {
            e.preventDefault();
            update({ symbol: symInput.toUpperCase() });
            setLegs([]);
          }}
        >
          <input list="symbols" className="sym-input" value={symInput} onChange={(e) => setSymInput(e.target.value.toUpperCase())} aria-label="Symbol" />
          <datalist id="symbols">
            {symbols.data?.map((s) => (
              <option key={s.symbol} value={s.symbol}>
                {s.name}
              </option>
            ))}
          </datalist>
          <input type="date" value={date} onChange={(e) => update({ date: e.target.value })} aria-label="As-of date" />
          <button type="submit">Load</button>
        </form>
      </div>

      {expiries.error && <ErrorBox>{expiries.error}</ErrorBox>}
      <div className="chips" role="tablist" aria-label="Expiries">
        {expiries.data?.map((e) => {
          const dte = Math.round((Date.parse(e) - Date.parse(date)) / 864e5);
          return (
            <button key={e} className={e === expiry ? 'chip active' : 'chip'} onClick={() => setExpiry(e)}>
              {e.slice(5)} <span className="dim">{dte}d</span>
            </button>
          );
        })}
      </div>

      {chain.error && <ErrorBox>{chain.error}</ErrorBox>}
      {chain.data && (
        <ChainView
          chain={chain.data}
          range={range}
          setRange={setRange}
          side={side}
          setSide={setSide}
          showGreeks={showGreeks}
          setShowGreeks={setShowGreeks}
          onPick={addLeg}
          legs={legs}
        />
      )}

      {chain.data && (
        <div className="grid2">
          <Panel title={<Tabs<ChartTab> value={chartTab} onChange={setChartTab} tabs={[{ id: 'smile', label: 'Volatility smile' }, { id: 'oi', label: 'Open interest' }]} />}>
            {chartTab === 'smile' ? <SmileChart data={smile(chain.data)} spot={chain.data.underlying_price} /> : <OpenInterestChart data={oi(chain.data)} spot={chain.data.underlying_price} />}
          </Panel>
          <Builder legs={legs} setLegs={setLegs} chain={chain.data} rf={settings.riskFreeRate} />
        </div>
      )}
    </div>
  );
}

function smile(c: Chain) {
  const m = new Map<number, { strike: number; call?: number; put?: number }>();
  for (const r of c.rows) {
    const row = m.get(r.strike) ?? { strike: r.strike };
    row[r.type] = r.iv;
    m.set(r.strike, row);
  }
  return [...m.values()].sort((a, b) => a.strike - b.strike);
}

function oi(c: Chain) {
  const m = new Map<number, { strike: number; call: number; put: number }>();
  for (const r of c.rows) {
    const row = m.get(r.strike) ?? { strike: r.strike, call: 0, put: 0 };
    row[r.type] = r.open_interest;
    m.set(r.strike, row);
  }
  return [...m.values()].sort((a, b) => a.strike - b.strike);
}

function ChainView({
  chain,
  range,
  setRange,
  side,
  setSide,
  showGreeks,
  setShowGreeks,
  onPick,
  legs,
}: {
  chain: Chain;
  range: number;
  setRange: (n: number) => void;
  side: Side;
  setSide: (s: Side) => void;
  showGreeks: boolean;
  setShowGreeks: (b: boolean) => void;
  onPick: (q: OptionQuote, qty: number) => void;
  legs: Leg[];
}) {
  const S = chain.underlying_price;
  const strikes = useMemo(() => {
    const all = [...new Set(chain.rows.map((r) => r.strike))].sort((a, b) => a - b);
    const atmIdx = all.reduce((bi, k, i) => (Math.abs(k - S) < Math.abs(all[bi] - S) ? i : bi), 0);
    return all.slice(Math.max(0, atmIdx - range), atmIdx + range + 1);
  }, [chain, range, S]);
  const by = useMemo(() => {
    const m = new Map<string, OptionQuote>();
    chain.rows.forEach((r) => m.set(`${r.type}${r.strike}`, r));
    return m;
  }, [chain]);
  const held = new Map(legs.map((l) => [l.q.contract, l.qty]));
  const callCols = showGreeks ? ['oi', 'vol', 'vega', 'theta', 'gamma', 'delta', 'iv', 'last', 'bid', 'ask'] : ['oi', 'vol', 'iv', 'last', 'bid', 'ask'];
  const putCols = [...callCols].reverse().map((c) => (c === 'bid' ? 'bid' : c === 'ask' ? 'ask' : c));
  // put side reads bid, ask, last, iv, ... outward from the strike
  const putOrder = ['bid', 'ask', ...putCols.filter((c) => c !== 'bid' && c !== 'ask')];
  const label: Record<string, string> = { oi: 'OI', vol: 'Vol', vega: 'Vega', theta: 'Theta', gamma: 'Gamma', delta: 'Delta', iv: 'IV', last: 'Last', bid: 'Bid', ask: 'Ask' };

  const cell = (q: OptionQuote | undefined, c: string): React.ReactElement<{ className?: string }> => {
    if (!q) return <td key={c} />;
    switch (c) {
      case 'bid':
        return (
          <td key={c} className="r pick bid" title="Sell at bid" onClick={() => onPick(q, -1)}>
            {num(q.bid)}
          </td>
        );
      case 'ask':
        return (
          <td key={c} className="r pick ask" title="Buy at ask" onClick={() => onPick(q, 1)}>
            {num(q.ask)}
          </td>
        );
      case 'last':
        return <td key={c} className="r">{num(q.last)}</td>;
      case 'iv':
        return <td key={c} className="r">{pct(q.iv, 1)}</td>;
      case 'delta':
        return <td key={c} className="r">{num(q.delta, 3)}</td>;
      case 'gamma':
        return <td key={c} className="r">{num(q.gamma, 4)}</td>;
      case 'theta':
        return <td key={c} className="r">{num(q.theta, 3)}</td>;
      case 'vega':
        return <td key={c} className="r">{num(q.vega, 3)}</td>;
      case 'vol':
        return <td key={c} className="r dim">{compact(q.volume)}</td>;
      case 'oi':
        return <td key={c} className="r dim">{compact(q.open_interest)}</td>;
      default:
        return <td key={c} />;
    }
  };

  const spotIdx = strikes.findIndex((k) => k > S);
  return (
    <Panel
      title={
        <span>
          {chain.symbol} <span className="spot">{usd(S, 2)}</span> <span className="dim">as of {chain.date} · expiry {chain.expiry}</span>
        </span>
      }
      actions={
        <div className="toolbar">
          <select value={side} onChange={(e) => setSide(e.target.value as Side)} aria-label="Show">
            <option value="both">Calls and puts</option>
            <option value="call">Calls only</option>
            <option value="put">Puts only</option>
          </select>
          <select value={range} onChange={(e) => setRange(Number(e.target.value))} aria-label="Strikes">
            {[5, 10, 15, 20].map((n) => (
              <option key={n} value={n}>
                ±{n} strikes
              </option>
            ))}
          </select>
          <label className="check">
            <input type="checkbox" checked={showGreeks} onChange={(e) => setShowGreeks(e.target.checked)} /> Greeks
          </label>
        </div>
      }
    >
      <p className="note">Click a bid to sell or an ask to buy; the legs go to the position builder below. Shaded cells are in the money.</p>
      <div className="table-wrap chain-wrap">
        <table className="table chain">
          <thead>
            <tr>
              {side !== 'put' && <th colSpan={callCols.length} className="side-head">Calls</th>}
              <th />
              {side !== 'call' && <th colSpan={putOrder.length} className="side-head">Puts</th>}
            </tr>
            <tr>
              {side !== 'put' && callCols.map((c) => <th key={'c' + c} className="r">{label[c]}</th>)}
              <th className="strike-h">Strike</th>
              {side !== 'call' && putOrder.map((c) => <th key={'p' + c} className="r">{label[c]}</th>)}
            </tr>
          </thead>
          <tbody>
            {strikes.map((k, idx) => {
              const c = by.get(`call${k}`);
              const p = by.get(`put${k}`);
              const rows = [];
              if (idx === spotIdx) {
                rows.push(
                  <tr key="spot" className="spot-row">
                    <td colSpan={99}>
                      ▸ {chain.symbol} {usd(S, 2)}
                    </td>
                  </tr>,
                );
              }
              rows.push(
                <tr key={k}>
                  {side !== 'put' && callCols.map((col) => itmCell(cell(c, col), k < S, 'c' + col))}
                  <td className="strike">
                    {k}
                    {(held.get(c?.contract ?? '') || held.get(p?.contract ?? '')) && <span className="held-dot" title="In builder" />}
                  </td>
                  {side !== 'call' && putOrder.map((col) => itmCell(cell(p, col), k > S, 'p' + col))}
                </tr>,
              );
              return rows;
            })}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

function itmCell(el: React.ReactElement<{ className?: string }>, itm: boolean, key: string) {
  return cloneElement(el, { key, className: `${el.props.className ?? ''}${itm ? ' itm' : ''}` });
}

function Builder({ legs, setLegs, chain, rf }: { legs: Leg[]; setLegs: (l: Leg[]) => void; chain: Chain; rf: number }) {
  const S = chain.underlying_price;
  const T = Math.max((Date.parse(chain.expiry) - Date.parse(chain.date)) / (365 * 864e5), 0);
  const net = legs.reduce((a, l) => a - l.qty * l.price * 100, 0); // + credit, - debit
  const greeks = legs.reduce(
    (a, l) => ({
      delta: a.delta + l.qty * l.q.delta * 100,
      gamma: a.gamma + l.qty * l.q.gamma * 100,
      theta: a.theta + l.qty * l.q.theta * 100,
      vega: a.vega + l.qty * l.q.vega * 100,
    }),
    { delta: 0, gamma: 0, theta: 0, vega: 0 },
  );
  const curve = useMemo(() => {
    if (!legs.length) return [];
    const lo = S * 0.8;
    const hi = S * 1.2;
    const pts = [];
    for (let i = 0; i <= 120; i++) {
      const s = lo + ((hi - lo) * i) / 120;
      let atExp = 0;
      let today = 0;
      for (const l of legs) {
        const intrinsic = l.q.type === 'call' ? Math.max(s - l.q.strike, 0) : Math.max(l.q.strike - s, 0);
        atExp += l.qty * (intrinsic - l.price) * 100;
        today += l.qty * (blackScholes(l.q.type, s, l.q.strike, T, l.q.iv, rf).price - l.price) * 100;
      }
      pts.push({ s: +s.toFixed(2), expiry: +atExp.toFixed(2), today: +today.toFixed(2) });
    }
    return pts;
  }, [legs, S, T, rf]);
  const maxP = curve.length ? Math.max(...curve.map((p) => p.expiry)) : 0;
  const maxL = curve.length ? Math.min(...curve.map((p) => p.expiry)) : 0;
  const breakevens = curve.flatMap((p, i) => (i > 0 && Math.sign(p.expiry) !== Math.sign(curve[i - 1].expiry) ? [p.s] : []));
  // the curve only spans ±20%, so an edge value may keep growing past it
  const open = (v: number, edge: number[]) => (edge.some((e) => Math.abs(e - v) < 1e-6) ? ' or more' : '');
  const edges = curve.length ? [curve[0].expiry, curve[curve.length - 1].expiry] : [];

  const code = legs
    .map((l) => `self.market_order("${l.q.contract}", ${l.qty})  # ${l.qty > 0 ? 'buy' : 'sell'} ${l.q.strike} ${l.q.type}`)
    .join('\n');

  return (
    <Panel
      title="Position builder"
      actions={
        legs.length > 0 && (
          <>
            <button onClick={() => navigator.clipboard.writeText(code)} title="Copy the legs as strategy code">
              Copy as code
            </button>
            <button onClick={() => setLegs([])}>Clear</button>
          </>
        )
      }
    >
      {legs.length === 0 ? (
        <Empty>Click bids and asks in the chain to build a position.</Empty>
      ) : (
        <>
          <table className="table compact">
            <thead>
              <tr>
                <th>Leg</th>
                <th className="r">Qty</th>
                <th className="r">Price</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {legs.map((l, i) => (
                <tr key={l.q.contract}>
                  <td>
                    <Badge tone={l.qty > 0 ? 'good' : 'bad'}>{l.qty > 0 ? 'Long' : 'Short'}</Badge> {l.q.strike} {l.q.type} {l.q.expiry.slice(5)}
                  </td>
                  <td className="r">
                    <input
                      type="number"
                      className="qty"
                      value={l.qty}
                      onChange={(e) => {
                        const v = Math.trunc(Number(e.target.value));
                        setLegs(v === 0 ? legs.filter((_, j) => j !== i) : legs.map((x, j) => (j === i ? { ...x, qty: v } : x)));
                      }}
                    />
                  </td>
                  <td className="r">{num(l.price)}</td>
                  <td className="r">
                    <button className="icon" aria-label="Remove leg" onClick={() => setLegs(legs.filter((_, j) => j !== i))}>
                      ✕
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="kpis small">
            <Stat label={net >= 0 ? 'Net credit' : 'Net debit'} value={usd(Math.abs(net))} />
            <Stat label="Max profit" value={usd(maxP) + open(maxP, edges)} tone="pos" />
            <Stat label="Max loss" value={usd(maxL) + open(maxL, edges)} tone="neg" />
            <Stat label="Breakevens" value={breakevens.map((b) => num(b, 1)).join(' / ') || '—'} />
            <Stat label="Delta" value={num(greeks.delta, 1)} />
            <Stat label="Gamma" value={num(greeks.gamma, 2)} />
            <Stat label="Theta / day" value={usd(greeks.theta, 2)} />
            <Stat label="Vega" value={usd(greeks.vega, 2)} />
          </div>
          <PayoffChart data={curve} spot={S} />
          <p className="note">Profit range shown for ±20% around spot. "Today" uses Black-Scholes with each leg's IV.</p>
        </>
      )}
    </Panel>
  );
}
