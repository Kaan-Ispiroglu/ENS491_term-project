import { useEffect, useMemo, useRef, useState } from 'react';
import { api, NETWORK_ERROR } from '../api/client';
import { askAssistant, readWithAssistant } from '../data/assistant';
import type { Question } from '../data/conversation';
import { QuestionCard } from '../components/QuestionCard';
import { QuickReplies } from '../components/QuickReplies';
import { Link, Navigate, useNavigate, useParams } from 'react-router-dom';
import { DepthLegend, FieldMap, cellRef } from '../components/FieldMap';
import { Icon } from '../components/Icon';
import { KIND_LABEL, KIND_PLURAL, Band, KindGlyph, VerdictStamp } from '../components/Marks';
import { cellKey, countCells, gapBand, paperValues, rankGap } from '../data/generate';
import { pendingView } from '../components/Pending';
import { isSetAside, useStore, visibleGaps } from '../data/store';
import { useProject } from '../data/useProject';
import type { Gap, GapKind, Paper, Project } from '../data/types';
import type { Answer } from '../data/conversation';
import { GOAL_LABEL } from './Home';
import { NotFound } from './NotFound';
import './map.css';

const FILTERS: Array<{ id: 'all' | GapKind; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'empty-cell', label: KIND_PLURAL['empty-cell'] },
  { id: 'contradiction', label: KIND_PLURAL.contradiction },
  { id: 'persistent', label: KIND_PLURAL.persistent },
  { id: 'bridge', label: KIND_PLURAL.bridge },
];

export function MapView() {
  const { id } = useParams();
  const { p, state, retry } = useProject(id);
  const pending = pendingView(state, retry);
  if (pending) return pending;
  if (!p) return <NotFound />;
  if (p.status === 'scoping') return <Navigate to={`/p/${p.id}/scope`} replace />;
  if (p.status === 'building') return <Navigate to={`/p/${p.id}/build`} replace />;
  return <Workspace p={p} key={p.id} />;
}

function Workspace({ p }: { p: Project }) {
  const { flags, mapCommand, visit, restoreGap } = useStore();
  const nav = useNavigate();
  const [initialX, initialY] = useMemo(() => startingAxes(p), [p.id]);
  const [xId, setX] = useState(initialX);
  const [yId, setY] = useState(initialY);
  const [selected, setSelected] = useState<string | null>(null);
  const [hoverGap, setHoverGap] = useState<string | null>(null);
  const [filter, setFilter] = useState<'all' | GapKind>('all');
  const [showClosed, setShowClosed] = useState(false);
  const [noteOpen, setNoteOpen] = useState(p.sinceLastVisit.length > 0);
  const lastSeq = useRef(mapCommand?.seq ?? 0);

  useEffect(() => {
    visit(p.id);
  }, [p.id]);

  // Instructions from the research assistant ("compare by language", "show only conflicts").
  useEffect(() => {
    if (!mapCommand || mapCommand.seq === lastSeq.current) return;
    lastSeq.current = mapCommand.seq;
    const { cmd } = mapCommand;
    if (cmd.type === 'filter') setFilter(cmd.kind);
    if (cmd.type === 'axes') {
      const nextX = cmd.x ?? (cmd.y === xId ? yId : xId);
      const nextY = cmd.y ?? yId;
      if (nextX !== nextY) {
        setX(nextX);
        setY(nextY);
        setSelected(null);
      }
    }
  }, [mapCommand, xId, yId]);

  const xDim = p.dims.find((d) => d.id === xId) ?? p.dims[0];
  const yDim = p.dims.find((d) => d.id === yId) ?? p.dims[1];
  const counts = useMemo(() => countCells(p.papers, xDim.id, yDim.id), [p, xDim, yDim]);
  const titleOnlyCount = useMemo(() => p.papers.filter((x) => x.titleOnly).length, [p]);
  const max = Math.max(1, ...counts.values());

  const gaps = visibleGaps(p, flags, { includeClosed: showClosed, includeDismissed: showClosed });
  const gapsByCell = useMemo(() => {
    const m = new Map<string, Gap>();
    for (const g of p.gaps) {
      if (!g.cell || Object.keys(g.cell).length !== 2) continue;
      const x = g.cell[xDim.id];
      const y = g.cell[yDim.id];
      if (isSetAside(g, flags)) continue;
      if (x && y && (showClosed || (g.verdict !== 'closed' && !flags.dismissed[g.id]))) m.set(cellKey(x, y), g);
    }
    return m;
  }, [p, xDim, yDim, showClosed, flags]);
  const setAside = useMemo(() => p.gaps.filter((g) => isSetAside(g, flags)), [p, flags]);
  const implausible = useMemo(() => {
    const keys = new Set(p.implausible.filter((h) => h[xDim.id] && h[yDim.id]).map((h) => cellKey(h[xDim.id], h[yDim.id])));
    for (const g of setAside) if (g.cell?.[xDim.id] && g.cell?.[yDim.id]) keys.add(cellKey(g.cell[xDim.id], g.cell[yDim.id]));
    return keys;
  }, [p, xDim, yDim, setAside]);

  const list = gaps.filter((g) => filter === 'all' || g.kind === filter).sort((a, b) => rankGap(b) - rankGap(a));
  const refOf = (g: Gap) => {
    if (!g.cell) return null;
    const c = xDim.values.findIndex((v) => v.id === g.cell?.[xDim.id]);
    const r = yDim.values.findIndex((v) => v.id === g.cell?.[yDim.id]);
    return c >= 0 && r >= 0 ? cellRef(c, r) : null;
  };
  const keyOf = (g: Gap) => (g.cell?.[xDim.id] && g.cell?.[yDim.id] ? cellKey(g.cell[xDim.id], g.cell[yDim.id]) : null);

  function onCell(key: string) {
    const gap = gapsByCell.get(key);
    if (gap) nav(`/p/${p.id}/gaps/${gap.id}`);
    else setSelected((s) => (s === key ? null : key));
  }

  const open = visibleGaps(p, flags).filter((g) => g.verdict === 'open').length;
  const shownGaps = [...gapsByCell.values()].length;

  return (
    <div className="mapview">
      <header className="mv-head">
        <div className="mv-kicker">
          <span className="t-label">{GOAL_LABEL[p.goal]}</span>
          {p.demo && (
            <span className="demo-pill" title="Papers and quotes are synthetic until the backend is connected">
              Demo data
            </span>
          )}
        </div>
        <h1 className="t-display mv-title">{p.topic}</h1>
        <p className="mv-abstract t-read">
          <b>{p.papers.length} papers</b> published between {p.window[0]} and {p.window[1]}, each read and placed on {p.dims.length}{' '}
          dimensions. {p.coverageEstimated === false ? (
            <>How much of the relevant literature the searches found could not be estimated.</>
          ) : (
            <>
              The searches found at most about <b>{Math.round(p.coverage * 100)}%</b> of the relevant literature.
            </>
          )}{' '}
          <b className="mv-open">{open} gaps</b> remain open after checking for prior work.
        </p>
        <div className="mv-head-actions">
          <Link to={`/p/${p.id}/scope`} className="btn">
            Edit dimensions
          </Link>
        </div>
      </header>

      {noteOpen && p.sinceLastVisit.length > 0 && (
        <aside className="mv-note" aria-label="Changes since your last visit">
          <div>
            <span className="t-label">Since your last visit</span>
            <ul>
              {p.sinceLastVisit.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
          </div>
          <button className="btn btn-ghost" onClick={() => setNoteOpen(false)} aria-label="Dismiss">
            <Icon name="x" />
          </button>
        </aside>
      )}

      <div className="mv-grid">
        <section className="mv-figure" aria-label="Field map">
          <div className="mv-controls">
            <span className="mv-controls-text">Compare</span>
            <select className="input" value={yDim.id} onChange={(e) => setY(e.target.value)} aria-label="Rows">
              {p.dims.map((d) => (
                <option key={d.id} value={d.id} disabled={d.id === xDim.id}>
                  {d.name}
                </option>
              ))}
            </select>
            <span className="mv-controls-text">against</span>
            <select className="input" value={xDim.id} onChange={(e) => setX(e.target.value)} aria-label="Columns">
              {p.dims.map((d) => (
                <option key={d.id} value={d.id} disabled={d.id === yDim.id}>
                  {d.name}
                </option>
              ))}
            </select>
            <button
              className="btn btn-ghost mv-swap"
              aria-label="Swap rows and columns"
              title="Swap rows and columns"
              onClick={() => {
                setX(yDim.id);
                setY(xDim.id);
                setSelected(null);
              }}
            >
              <Icon name="swap" />
            </button>
          </div>

          <div className="mv-plate">
            <FieldMap
              key={`${xDim.id}-${yDim.id}`}
              xDim={xDim}
              yDim={yDim}
              counts={counts}
              gapsByCell={gapsByCell}
              bandOf={gapBand}
              implausible={implausible}
              selected={hoverGap ?? selected}
              onSelect={onCell}
              label={`${p.topic}: ${yDim.name} against ${xDim.name}`}
            />
          </div>
          <p className="t-caption mv-caption">
            <b>Figure 1.</b> {yDim.name} against {xDim.name.toLowerCase()} across {p.papers.length} papers ({p.window[0]}–{p.window[1]}).
            Darker cells hold more papers; the number is the paper count. {shownGaps > 0 ? `${shownGaps} red cells mark gaps, each with a note on whether it is likely still open.` : 'No gaps fall on these two dimensions.'} Select a cell to see its papers.
          </p>
          {titleOnlyCount > 0 && (
            <p className="t-caption mv-caption" data-testid="title-only-note">
              {titleOnlyCount} {titleOnlyCount === 1 ? 'paper is' : 'papers are'} placed from {titleOnlyCount === 1 ? 'its title' : 'their titles'} because no abstract is available.
            </p>
          )}
          <DepthLegend max={max} />
          <label className="toggle">
            <input type="checkbox" checked={showClosed} onChange={(e) => setShowClosed(e.target.checked)} />
            <span className="toggle-track" aria-hidden />
            Also show gaps that were addressed or dismissed
          </label>
        </section>

        <aside className="mv-side" aria-label="Map details">
          {selected && !gapsByCell.get(selected) ? (
            <CellInspector
              p={p}
              cellKeyStr={selected}
              xId={xDim.id}
              yId={yDim.id}
              onClose={() => setSelected(null)}
              refLabel={(() => {
                const [xv, yv] = selected.split('|');
                return cellRef(xDim.values.findIndex((v) => v.id === xv), yDim.values.findIndex((v) => v.id === yv));
              })()}
            />
          ) : (
            <section className="gaplist" aria-labelledby="gaps-h">
              <div className="gaplist-head">
                <h2 id="gaps-h" className="t-display gaplist-title">
                  Gaps, ranked
                </h2>
                <p className="gaplist-sort">By strength of the signal, how likely each is to be still open, and how feasible it is to study.</p>
              </div>
              <div className="filters" role="tablist" aria-label="Type of gap">
                {FILTERS.map((f) => (
                  <button key={f.id} role="tab" aria-selected={filter === f.id} className="filter" onClick={() => setFilter(f.id)}>
                    {f.label}
                  </button>
                ))}
              </div>
              {list.length === 0 ? (
                <p className="gaplist-empty">No gaps of this type. Choose another type, or also show addressed and dismissed gaps.</p>
              ) : (
                <ol className="gaps">
                  {list.map((g) => {
                    const ref = refOf(g);
                    const dismissed = flags.dismissed[g.id];
                    return (
                      <li key={g.id}>
                        <Link
                          to={`/p/${p.id}/gaps/${g.id}`}
                          className={`gaprow ${dismissed ? 'is-dismissed' : ''}`}
                          onMouseEnter={() => setHoverGap(keyOf(g))}
                          onMouseLeave={() => setHoverGap(null)}
                          onFocus={() => setHoverGap(keyOf(g))}
                          onBlur={() => setHoverGap(null)}
                        >
                          <KindGlyph kind={g.kind} />
                          <span className="gaprow-main">
                            <span className="gaprow-title t-read">{g.title}</span>
                            <span className="gaprow-meta">
                              {KIND_LABEL[g.kind]}
                              {ref && <span className="gaprow-ref">cell {ref}</span>}
                              {flags.watched[g.id] && <span>· watching</span>}
                              {dismissed && <span>· dismissed</span>}
                            </span>
                          </span>
                          <span className="gaprow-right">
                            <VerdictStamp verdict={g.verdict} size="sm" />
                            <Band gap={g} />
                          </span>
                        </Link>
                      </li>
                    );
                  })}
                </ol>
              )}
              {setAside.length > 0 && (
                <details className="setaside">
                  <summary>Set aside as implausible ({setAside.length})</summary>
                  <p className="setaside-note">
                    These combinations looked implausible, so they were kept out of the ranking and not checked for prior work. Restore one if
                    it is worth studying.
                  </p>
                  <ul className="setaside-list">
                    {setAside.map((g) => (
                      <li key={g.id} className="setaside-row">
                        <span className="t-read">{g.title}</span>
                        <button type="button" className="btn btn-ghost" onClick={() => restoreGap(g.id)} aria-label={`Restore ${g.title}`}>
                          Restore
                        </button>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </section>
          )}
        </aside>
      </div>
    </div>
  );
}

function CellInspector({
  p,
  cellKeyStr,
  xId,
  yId,
  onClose,
  refLabel,
}: {
  p: Project;
  cellKeyStr: string;
  xId: string;
  yId: string;
  onClose: () => void;
  refLabel: string;
}) {
  const [xv, yv] = cellKeyStr.split('|');
  const xDim = p.dims.find((d) => d.id === xId)!;
  const yDim = p.dims.find((d) => d.id === yId)!;
  const papers = p.papers.filter((x) => paperValues(x, xId).includes(xv) && paperValues(x, yId).includes(yv)).sort((a, b) => b.citations - a.citations);
  const xl = xDim.values.find((v) => v.id === xv)?.label;
  const yl = yDim.values.find((v) => v.id === yv)?.label;
  /** Labels of the paper's values on these two dimensions other than the ones of this cell. */
  const otherValues = (x: Paper) =>
    [
      ...paperValues(x, xId).filter((v) => v !== xv).map((v) => xDim.values.find((d) => d.id === v)?.label ?? v),
      ...paperValues(x, yId).filter((v) => v !== yv).map((v) => yDim.values.find((d) => d.id === v)?.label ?? v),
    ].filter((l, i, all) => all.indexOf(l) === i);
  const firstYear = papers.length ? Math.min(...papers.map((x) => x.year)) : null;
  const { mode, splitValue } = useStore();
  const nav = useNavigate();
  const listRef = useRef<HTMLOListElement>(null);
  const [split, setSplit] = useState<null | { dimId: string; valueId: string; label: string; q?: Question; error?: string; busy?: boolean }>(null);

  useEffect(() => setSplit(null), [cellKeyStr]);

  async function startSplit(dimId: string, valueId: string, label: string) {
    setSplit({ dimId, valueId, label });
    try {
      const q = await api.suggestSplit(p.id, dimId, valueId);
      setSplit((s) => (s && s.valueId === valueId ? { ...s, q } : s));
    } catch (e) {
      setSplit((s) => (s ? { ...s, error: e instanceof Error ? e.message : NETWORK_ERROR } : s));
    }
  }

  async function confirmSplit(a: Answer) {
    if (!split?.q) return;
    const into = a.selected.map((id) => split.q!.options.find((o) => o.id === id)?.label ?? id);
    if (a.other?.trim()) into.push(a.other.trim());
    setSplit({ ...split, busy: true, error: undefined });
    try {
      await splitValue(p.id, split.dimId, split.valueId, into);
      nav(`/p/${p.id}/build`);
    } catch (e) {
      setSplit((s) => (s ? { ...s, busy: false, error: e instanceof Error ? e.message : NETWORK_ERROR } : s));
    }
  }

  const chips = [
    papers.length === 0
      ? { label: 'Why is this empty?', onClick: () => askAssistant(`Why is there no paper on ${xl} with ${yl}?`) }
      : { label: 'What do these papers study?', onClick: () => askAssistant(`What do the papers on ${xl} with ${yl} study?`) },
    ...(papers.length > 0 ? [{ label: 'Show these papers', onClick: () => listRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }) }] : []),
    ...(mode === 'api'
      ? [
          { label: `Split “${xl}” into finer values`, onClick: () => startSplit(xId, xv, xl ?? xv) },
          { label: `Split “${yl}” into finer values`, onClick: () => startSplit(yId, yv, yl ?? yv) },
        ]
      : []),
  ];

  return (
    <section className="inspector" aria-labelledby="cell-h">
      <div className="inspector-head">
        <button className="btn btn-ghost" onClick={onClose}>
          <Icon name="back" /> All gaps
        </button>
        <span className="inspector-ref">Cell {refLabel}</span>
      </div>
      <h2 id="cell-h" className="t-display inspector-title">
        {xl} <span className="inspector-x">and</span> {yl}
      </h2>
      <p className="inspector-sum t-read">
        {papers.length === 0 ? (
          'No papers. This combination was either judged not to make sense, or ranked too low to check as a gap.'
        ) : (
          <>
            <b>{papers.length} papers</b> since {firstYear}, most cited first.
          </>
        )}
      </p>
      <QuickReplies items={chips} label="Ask about this cell" />
      {split && (
        <div className="split-overlay" role="dialog" aria-modal="true" aria-label={`Split ${split.label}`} onKeyDown={(e) => e.key === 'Escape' && !split.busy && setSplit(null)}>
          <div className="split-panel">
            {split.error ? (
              <p className="split-note" role="alert">
                {split.error}
              </p>
            ) : split.q ? (
              <QuestionCard question={split.q} submitLabel="Split and re-check" busy={split.busy} autoFocus onSubmit={confirmSplit} />
            ) : (
              <p className="split-note" role="status">
                Looking at the papers on “{split.label}” for finer values…
              </p>
            )}
            <button className="btn btn-ghost" disabled={split.busy} onClick={() => setSplit(null)}>
              Cancel
            </button>
          </div>
        </div>
      )}
      <ol className="papers" ref={listRef}>
        {papers.slice(0, 12).map((x) => (
          <li key={x.id} className="paper">
            <span className="paper-ref t-read">
              {x.authors} ({x.year}). <i>{x.title}</i>. {x.venue}.
            </span>
            <span className="paper-meta">
              Cited {x.citations} times{x.openAccess ? ' · open access' : ''}
              {x.titleOnly && <span className="paper-tag"> · Title only</span>}
            </span>
            {otherValues(x).length > 0 && <span className="paper-meta">also: {otherValues(x).join(', ')}</span>}
            {mode === 'api' && !x.titleOnly && (
              <button
                type="button"
                className="btn btn-ghost paper-read"
                onClick={() => readWithAssistant({ projectId: p.id, id: x.id, title: x.title })}
                aria-label={`Read with the assistant: ${x.title}`}
              >
                Read with the assistant
              </button>
            )}
          </li>
        ))}
      </ol>
      {papers.length > 12 && <p className="inspector-more">and {papers.length - 12} more</p>}
    </section>
  );
}

/** Open on the two dimensions of the best-ranked gap, so the map starts where the gaps are. */
function startingAxes(p: Project): [string, string] {
  const ids = new Set(p.dims.map((d) => d.id));
  const best = [...p.gaps]
    .filter((g) => g.verdict !== 'closed' && !g.setAside && g.cell && Object.keys(g.cell).length === 2)
    .sort((a, b) => rankGap(b) - rankGap(a))[0];
  const keys = best ? Object.keys(best.cell!) : [];
  if (keys.length === 2 && keys.every((k) => ids.has(k))) {
    const order = p.dims.map((d) => d.id);
    keys.sort((a, b) => order.indexOf(a) - order.indexOf(b));
    return [keys[0], keys[1]];
  }
  return [p.dims[0].id, p.dims[1].id];
}
