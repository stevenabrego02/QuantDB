import type { BacktestSummary } from '../api/types';
import { pct, shortDate } from '../lib/format';
import { Badge } from './ui';

export function RunItem({ b, onClick, full }: { b: BacktestSummary; onClick: () => void; full?: boolean }) {
  const ret = b.stats?.total_return;
  return (
    <li onClick={onClick} className="clickable">
      <div className="name">{full ? b.name : (b.name.split(' · ')[1] ?? b.name)}</div>
      <div className="meta">
        <StatusBadge status={b.status} /> {shortDate(b.start)} → {shortDate(b.end)}
        {ret != null && <span className={ret >= 0 ? 'pos' : 'neg'}> {pct(ret)}</span>}
      </div>
    </li>
  );
}

export function StatusBadge({ status }: { status: BacktestSummary['status'] }) {
  const tone = { completed: 'good', running: 'info', queued: 'info', failed: 'bad', cancelled: 'muted' }[status];
  const icon = { completed: '✓', running: '◌', queued: '…', failed: '✕', cancelled: '–' }[status];
  return (
    <Badge tone={tone}>
      {icon} {status}
    </Badge>
  );
}

