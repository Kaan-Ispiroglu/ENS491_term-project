import { useMemo } from 'react';
import { Link } from 'react-router-dom';
import { FieldMap } from '../components/FieldMap';
import { cellKey, countCells } from '../data/generate';
import { isSetAside, useStore, visibleGaps } from '../data/store';
import type { Gap, Project } from '../data/types';
import './home.css';

export const GOAL_LABEL = { thesis: 'For a thesis topic', grant: 'For a grant proposal', 'related-work': 'For a related-work section' } as const;

export function fmtDate(iso: string) {
  return new Date(iso + 'T12:00:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' });
}

const countOf = (p: Project) => p.paperCount ?? p.papers.length;

function Entry({ p, n }: { p: Project; n: number }) {
  const { flags } = useStore();
  const [x, y] = p.dims;
  const counts = useMemo(() => (x && y ? countCells(p.papers, x.id, y.id) : new Map<string, number>()), [p, x, y]);
  const gapsByCell = useMemo(() => {
    const m = new Map<string, Gap>();
    if (!x || !y) return m;
    for (const g of p.gaps) if (!isSetAside(g, flags) && g.cell?.[x.id] && g.cell?.[y.id] && g.verdict !== 'closed') m.set(cellKey(g.cell[x.id], g.cell[y.id]), g);
    return m;
  }, [p, x, y, flags]);

  const open = visibleGaps(p, flags).filter((g) => g.verdict === 'open').length;
  const to = p.status === 'scoping' ? `/p/${p.id}/scope` : p.status === 'building' ? `/p/${p.id}/build` : `/p/${p.id}`;

  return (
    <li className="entry">
      <Link to={to} className="entry-link">
        <figure className="entry-fig" aria-hidden>
          {p.status === 'ready' && x && y ? (
            <FieldMap xDim={x} yDim={y} counts={counts} gapsByCell={gapsByCell} compact animate={false} label="" />
          ) : (
            <div className="entry-blank" style={{ gridTemplateColumns: `repeat(${x?.values.length ?? 4}, 1fr)` }}>
              {Array.from({ length: (x?.values.length ?? 4) * (y?.values.length ?? 4) }).map((_, i) => (
                <span key={i} />
              ))}
            </div>
          )}
        </figure>
        <div className="entry-text">
          <span className="entry-num t-data">{n}.</span>
          <h2 className="entry-title t-display">{p.topic}</h2>
          <p className="entry-sub">
            {GOAL_LABEL[p.goal]} · papers from {p.window[0]} to {p.window[1]}
          </p>
          {p.status === 'ready' ? (
            <p className="entry-facts">
              <b className="t-data">{countOf(p)}</b> papers, <b className="t-data entry-open">{open}</b> open gap{open === 1 ? '' : 's'},{' '}
              {p.coverageEstimated === false ? (
                'search coverage could not be estimated.'
              ) : (
                <>
                  at most about <b className="t-data">{Math.round(p.coverage * 100)}%</b> of the literature found.
                </>
              )}
            </p>
          ) : (
            <p className="entry-facts">
              <i>{p.status === 'scoping' ? 'Draft. The dimensions still need your confirmation.' : 'Being built now.'}</i>
            </p>
          )}
          {p.sinceLastVisit.length > 0 && (
            <p className="entry-change">
              <span className="dot" aria-hidden /> {p.sinceLastVisit.length} changes since your last visit
            </p>
          )}
        </div>
      </Link>
    </li>
  );
}

const EVENT_LABEL = { closed: 'Gap addressed', strengthened: 'Gap strengthened', weakened: 'Gap weakened', 'new-evidence': 'New evidence' } as const;

export function Home() {
  const { projects, listState, reloadList, mode } = useStore();
  const events = projects
    .flatMap((p) => p.events.map((e) => ({ ...e, project: p, gap: p.gaps.find((g) => g.id === e.gapId) })))
    .sort((a, b) => b.date.localeCompare(a.date))
    .slice(0, 3);

  return (
    <div className="home">
      <header className="home-head">
        <h1 className="t-display home-title">Your research maps</h1>
        <p className="home-sub t-read">
          Each map charts the published literature on one question: which combinations have been studied, and which have not. Gaps are
          marked in red, and each one has been checked against the literature before it is shown to you.
        </p>
        <Link to="/new" className="btn btn-primary btn-lg">
          Map a new research area
        </Link>
      </header>

      {events.length > 0 && (
        <section className="changes" aria-labelledby="changes-h">
          <h2 id="changes-h" className="t-label">
            Since your last visit
          </h2>
          <ol className="changes-list">
            {events.map((e) => (
              <li key={e.gapId + e.date}>
                <Link to={`/p/${e.project.id}/gaps/${e.gapId}`} className={`change change-${e.kind}`}>
                  <span className="change-date">{fmtDate(e.date)}</span>
                  <span className="change-body">
                    <span className="change-kind">{EVENT_LABEL[e.kind]}</span>
                    <span className="change-title t-read">{e.gap?.title}</span>
                    <span className="change-text">{e.text}</span>
                  </span>
                </Link>
              </li>
            ))}
          </ol>
        </section>
      )}

      <section aria-labelledby="maps-h">
        <h2 id="maps-h" className="t-label section-rule">
          Maps
        </h2>
        {listState === 'loading' && projects.length === 0 && (
          <p className="home-sub t-read" role="status">
            Loading your maps…
          </p>
        )}
        {listState === 'error' && (
          <p className="home-sub t-read" role="alert">
            Could not reach the server. Try again.{' '}
            <button className="btn" onClick={reloadList}>
              Try again
            </button>
          </p>
        )}
        {mode === 'api' && listState === 'ready' && projects.length === 0 && (
          <p className="home-sub t-read">You have no maps yet. Map a research area to begin.</p>
        )}
        <ol className="entries">
          {projects.map((p, i) => (
            <Entry key={p.id} p={p} n={i + 1} />
          ))}
        </ol>
      </section>
    </div>
  );
}
