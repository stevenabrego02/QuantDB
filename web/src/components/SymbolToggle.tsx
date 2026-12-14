import { SYMBOLS } from '../lib/universe';

/** SPY / QQQ switch used wherever a symbol is picked. */
export default function SymbolToggle({ value, onChange }: { value: string; onChange: (s: string) => void }) {
  return (
    <div className="seg" role="radiogroup" aria-label="Symbol">
      {SYMBOLS.map((s) => (
        <button key={s} role="radio" aria-checked={value === s} className={value === s ? 'active' : ''} onClick={() => onChange(s)} type="button">
          {s}
        </button>
      ))}
    </div>
  );
}
