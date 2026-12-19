import { useMemo, useRef, useState, type CSSProperties, type KeyboardEvent } from 'react';
import { BAND_LABEL, cellKey } from '../data/generate';
import type { Dimension, Gap, GapBand } from '../data/types';
import './fieldmap.css';

export const colRef = (i: number) => String.fromCharCode(65 + i);
export const cellRef = (col: number, row: number) => `${colRef(col)}${row + 1}`;

/** Square-root scale so a few very busy cells don't wash out the rest. */
export function depthLevel(count: number, max: number) {
  if (count <= 0) return 0;
  return Math.max(1, Math.min(6, Math.ceil(Math.sqrt(count / Math.max(1, max)) * 6)));
}

const BAND_SHORT: Record<GapBand, string> = { likely: 'Likely', uncertain: 'Unsure', unlikely: 'Studied' };

interface Props {
  xDim: Dimension;
  yDim: Dimension;
  counts: Map<string, number>;
  gapsByCell?: Map<string, Gap>;
  bandOf?: (g: Gap) => GapBand | null;
  implausible?: Set<string>;
  selected?: string | null;
  onSelect?: (key: string) => void;
  compact?: boolean;
  animate?: boolean;
  label: string;
}

export function FieldMap({
  xDim,
  yDim,
  counts,
  gapsByCell,
  bandOf,
  implausible,
  selected,
  onSelect,
  compact = false,
  animate = true,
  label,
}: Props) {
  const [hot, setHot] = useState<{ c: number; r: number } | null>(null);
  const gridRef = useRef<HTMLDivElement>(null);
  const max = useMemo(() => Math.max(1, ...counts.values()), [counts]);
  const cols = xDim.values.length;

  function onKey(e: KeyboardEvent<HTMLDivElement>) {
    const t = e.target as HTMLElement;
    const c = Number(t.dataset.c);
    const r = Number(t.dataset.r);
    if (Number.isNaN(c) || Number.isNaN(r)) return;
    const moves: Record<string, [number, number]> = {
      ArrowRight: [1, 0],
      ArrowLeft: [-1, 0],
      ArrowDown: [0, 1],
      ArrowUp: [0, -1],
    };
    const m = moves[e.key];
    if (!m) return;
    e.preventDefault();
    const next = gridRef.current?.querySelector<HTMLElement>(`[data-c="${c + m[0]}"][data-r="${r + m[1]}"]`);
    next?.focus();
  }

  return (
    <div
      className={`fm ${compact ? 'fm-compact' : ''} ${animate ? 'fm-animate' : ''}`}
      style={{ '--cols': cols } as CSSProperties}
      onMouseLeave={() => setHot(null)}
    >
      {!compact && (
        <div className="fm-head" aria-hidden>
          <div className="fm-corner">
            <span className="fm-corner-x t-label">{xDim.name} →</span>
            <span className="t-label">↓ {yDim.name}</span>
          </div>
          {xDim.values.map((x, c) => (
            <div key={x.id} className={`fm-col ${hot?.c === c ? 'is-hot' : ''}`}>
              <span className="fm-ref t-data">{colRef(c)}</span>
              <span className="fm-col-label">{x.label}</span>
            </div>
          ))}
        </div>
      )}
      <div className="fm-body" role="grid" aria-label={label} ref={gridRef} onKeyDown={onKey}>
        {yDim.values.map((y, r) => (
          <div className="fm-row" role="row" key={y.id}>
            {!compact && (
              <div className={`fm-rowhead ${hot?.r === r ? 'is-hot' : ''}`} role="rowheader">
                <span className="fm-ref t-data">{r + 1}</span>
                <span className="fm-row-label">{y.label}</span>
              </div>
            )}
            {xDim.values.map((x, c) => {
              const key = cellKey(x.id, y.id);
              const n = counts.get(key) ?? 0;
              const gap = n === 0 ? gapsByCell?.get(key) : undefined;
              const isImplausible = n === 0 && !gap && implausible?.has(key);
              const level = depthLevel(n, max);
              const band = gap && bandOf ? bandOf(gap) : null;
              const ref = cellRef(c, r);
              // A gap cell's name starts with the words it shows ("Likely gap"), so voice-control
              // users can say what they see, and screen readers hear it first (WCAG 2.5.3).
              const desc = gap
                ? `${band ? `${BAND_SHORT[band]} gap` : 'Gap'}. ${ref}: ${x.label} × ${y.label}. No papers${band ? `; ${BAND_LABEL[band].toLowerCase()}` : ', not yet checked'}.`
                : isImplausible
                  ? `${ref}: ${x.label} × ${y.label}. No papers. This combination does not make sense.`
                  : `${ref}: ${x.label} × ${y.label}. ${n} papers.`;
              return (
                <button
                  key={key}
                  type="button"
                  role="gridcell"
                  className={[
                    'fm-cell',
                    `lv-${level}`,
                    gap ? `is-gap gap-${gap.verdict}` : '',
                    isImplausible ? 'is-implausible' : '',
                    selected === key ? 'is-selected' : '',
                    hot && (hot.c === c || hot.r === r) ? 'is-axis' : '',
                  ].join(' ')}
                  style={{ '--i': c + r } as CSSProperties}
                  data-c={c}
                  data-r={r}
                  aria-label={desc}
                  title={compact ? desc : undefined}
                  tabIndex={compact ? -1 : 0}
                  onMouseEnter={() => setHot({ c, r })}
                  onFocus={() => setHot({ c, r })}
                  onClick={() => onSelect?.(key)}
                >
                  {!compact && (
                    <>
                      {gap ? (
                        <span className="fm-gap">
                          <span className="fm-gap-p t-data">{band ? BAND_SHORT[band] : '?'}</span>{' '}
                          <span className="fm-gap-tag">gap</span>
                        </span>
                      ) : isImplausible ? (
                        <span className="fm-na">—</span>
                      ) : (
                        <span className="fm-n t-data">{n}</span>
                      )}
                    </>
                  )}
                </button>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

export function DepthLegend({ max }: { max: number }) {
  // Upper bound of each level under the square-root scale.
  const bounds = [1, 2, 3, 4, 5, 6].map((l) => Math.round(Math.pow(l / 6, 2) * max));
  return (
    <div className="legend" aria-label="Map legend">
      <span className="t-label">Papers per combination</span>
      <div className="legend-ramp">
        {bounds.map((b, i) => (
          <span key={i} className={`legend-step lv-${i + 1}`}>
            <span className="t-data">{i === 0 ? (b > 1 ? `1–${b}` : '1') : `≤${b}`}</span>
          </span>
        ))}
      </div>
      <span className="legend-item">
        <span className="legend-swatch legend-gap" />
        Gap: unstudied, between well-studied neighbours
      </span>
      <span className="legend-item">
        <span className="legend-swatch legend-na" />
        Combination that does not make sense
      </span>
    </div>
  );
}
