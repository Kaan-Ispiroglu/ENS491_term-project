import type { GapKind, Verdict } from '../data/types';
import './marks.css';

export const VERDICT_LABEL: Record<Verdict, string> = {
  open: 'Open',
  partial: 'Partly open',
  closed: 'Already addressed',
  unverified: 'Not yet checked',
};

export function VerdictStamp({ verdict, size = 'md' }: { verdict: Verdict; size?: 'sm' | 'md' | 'lg' }) {
  return <span className={`stamp stamp-${verdict} stamp-${size}`}>{VERDICT_LABEL[verdict]}</span>;
}

export const KIND_LABEL: Record<GapKind, string> = {
  'empty-cell': 'Unstudied combination',
  bridge: 'Missing link',
  contradiction: 'Conflicting findings',
  persistent: 'Recurring limitation',
};

export const KIND_PLURAL: Record<GapKind, string> = {
  'empty-cell': 'Unstudied combinations',
  bridge: 'Missing links',
  contradiction: 'Conflicting findings',
  persistent: 'Recurring limitations',
};

/** Small legend symbol per gap kind, drawn like the marks in a figure key. */
export function KindGlyph({ kind, size = 18 }: { kind: GapKind; size?: number }) {
  return (
    <svg className="kind-glyph" width={size} height={size} viewBox="0 0 20 20" aria-hidden>
      {kind === 'empty-cell' && (
        <>
          <rect x="3" y="3" width="14" height="14" fill="var(--mark-hatch)" />
          <rect x="3" y="3" width="14" height="14" fill="none" stroke="var(--mark)" strokeWidth="1.3" />
        </>
      )}
      {kind === 'bridge' && (
        <>
          <circle cx="4" cy="14" r="2.3" fill="var(--ink-2)" />
          <circle cx="16" cy="14" r="2.3" fill="var(--ink-2)" />
          <path d="M4 14 Q10 1 16 14" fill="none" stroke="var(--mark)" strokeWidth="1.4" strokeDasharray="2.4 1.8" />
        </>
      )}
      {kind === 'contradiction' && (
        <>
          <path d="M3 7h10m0 0l-3-3m3 3l-3 3" fill="none" stroke="var(--ink-2)" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
          <path d="M17 13H7m0 0l3-3m-3 3l3 3" fill="none" stroke="var(--mark)" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
        </>
      )}
      {kind === 'persistent' && (
        <>
          <path d="M3 5h14M3 10h14M3 15h14" stroke="var(--rule)" strokeWidth="1.3" />
          <path d="M3 5h9M3 10h11M3 15h13" stroke="var(--mark)" strokeWidth="1.6" strokeLinecap="round" />
        </>
      )}
    </svg>
  );
}

export const pct = (v: number) => `${Math.round(v * 100)}%`;

/** How likely a gap is still open, shown as a percentage with a thin bar. */
export function Probability({ value, compact = false }: { value: number | null; compact?: boolean }) {
  if (value === null) return <span className="prob prob-none">not checked</span>;
  return (
    <span className={`prob ${compact ? 'prob-compact' : ''}`} title={`${pct(value)} likely still open`}>
      <span className="prob-track" aria-hidden>
        <span className="prob-fill" style={{ width: pct(value) }} />
      </span>
      <span className="t-data prob-num">{pct(value)}</span>
    </span>
  );
}
