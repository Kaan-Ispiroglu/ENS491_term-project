import type { ReactNode } from 'react';
import './quickreplies.css';

export interface QuickReply {
  label: string;
  onClick: () => void;
  /** Shows the chip as switched on (a panel it opened is showing). */
  pressed?: boolean;
  disabled?: boolean;
  icon?: ReactNode;
}

interface Props {
  items: QuickReply[];
  /** Short lead-in, e.g. "What do you think of this gap?". */
  label?: string;
  /** Tighter chips for the assistant panel. */
  compact?: boolean;
}

/** A row of small, quiet, ink-outlined chips: replies the reader can click instead of typing. */
export function QuickReplies({ items, label, compact }: Props) {
  if (items.length === 0) return null;
  return (
    <div className={`qr ${compact ? 'qr-compact' : ''}`} role="group" aria-label={label}>
      {label && <span className="qr-label">{label}</span>}
      <div className="qr-chips">
        {items.map((it) => (
          <button
            key={it.label}
            type="button"
            className="qr-chip"
            aria-pressed={it.pressed}
            disabled={it.disabled}
            onClick={it.onClick}
          >
            {it.icon}
            {it.label}
          </button>
        ))}
      </div>
    </div>
  );
}
