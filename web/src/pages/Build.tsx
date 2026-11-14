import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, Navigate, useParams } from 'react-router-dom';
import { NETWORK_ERROR, api, openBuildEvents } from '../api/client';
import { FieldMap } from '../components/FieldMap';
import { Icon } from '../components/Icon';
import { pendingView } from '../components/Pending';
import { DEMO } from '../config';
import { cellKey, countCells, detectEmptyCells, gapBand } from '../data/generate';
import { materialize, useStore } from '../data/store';
import { useProject } from '../data/useProject';
import type { Gap, GapBand, Project } from '../data/types';
import { NotFound } from './NotFound';
import './build.css';

const STAGES = [
  { id: 'harvest', name: 'Finding papers', end: 3200, doing: 'Two independent searches, spread across the years you chose' },
  { id: 'map', name: 'Reading', end: 8600, doing: 'Placing each paper on your dimensions, keeping the sentence that justifies it' },
  { id: 'detect', name: 'Looking for gaps', end: 10000, doing: 'Comparing unstudied combinations with their neighbours' },
  { id: 'tribunal', name: 'Checking prior work', end: 13600, doing: 'Searching for papers that already fill each candidate gap' },
  { id: 'argue', name: 'Writing reports', end: 15000, doing: 'A cited report for each gap that survives' },
] as const;
const END = STAGES[STAGES.length - 1].end;

const ease = (t: number) => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 2.2);

/** The map is built by the server (progress arrives as events), or replayed from demo data. */
export function Build() {
  return DEMO ? <DemoBuild /> : <ApiBuild />;
}

function DemoBuild() {
  const { id } = useParams();
  const { project, finishBuild } = useStore();
  const p = project(id);
  const alreadyBuilt = p?.status === 'ready';
  const [elapsed, setElapsed] = useState(alreadyBuilt ? END : 0);
  const finished = useRef(alreadyBuilt);

  const papers = useMemo(() => (p ? (alreadyBuilt ? p.papers : materialize(p.dims, p.seed, p.window)) : []), [p?.id]);
  const gaps = useMemo(() => (p ? (alreadyBuilt ? p.gaps : detectEmptyCells(papers, p.dims, [], p.seed)) : []), [papers]);

  useEffect(() => {
    if (finished.current) return;
    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = now - start;
      setElapsed(t);
      if (t < END) raf = requestAnimationFrame(tick);
      else if (!finished.current && p) {
        finished.current = true;
        finishBuild(p.id);
      }
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  if (!p) return <NotFound />;
  const [xDim, yDim] = p.dims;

  const stageIdx = STAGES.findIndex((s) => elapsed < s.end);
  const current = stageIdx === -1 ? STAGES.length : stageIdx;
  const done = elapsed >= END;
  const phase = (i: number) => ease((elapsed - (i === 0 ? 0 : STAGES[i - 1].end)) / (STAGES[i].end - (i === 0 ? 0 : STAGES[i - 1].end)));

  const total = papers.length;
  const found = Math.round(phase(0) * total * 1.84);
  const mapped = Math.round(phase(1) * total);
  const visible = current === 0 ? Math.round(phase(0) * total * 0.35) : mapped;
  const showGaps = current >= 3;
  const checked = Math.round(phase(3) * Math.min(6, gaps.length));
  const verified = gaps.slice(0, current >= 4 ? 6 : checked);

  const counts = countCells(papers.slice(0, visible), xDim.id, yDim.id);
  const gapsByCell = new Map<string, Gap>();
  if (showGaps)
    for (const g of gaps)
      if (g.cell?.[xDim.id] && g.cell?.[yDim.id]) gapsByCell.set(cellKey(g.cell[xDim.id], g.cell[yDim.id]), g);
  const bandOf = (g: Gap) => (verified.includes(g) ? gapBand(g) : null);

  const years = Array.from({ length: p.window[1] - p.window[0] + 1 }, (_, i) => p.window[0] + i);
  const byYear = years.map((y) => papers.slice(0, Math.max(visible, current === 0 ? Math.min(total, found) : visible)).filter((x) => x.year === y).length);
  const maxYear = Math.max(1, ...years.map((y) => papers.filter((x) => x.year === y).length));

  const log = [
    { t: 200, text: `Generated ${8 + (p.seed % 9)} sub-queries from your dimensions` },
    { t: 900, text: 'Keyword search: first results in' },
    { t: 1500, text: 'Meaning-based search: first results in' },
    { t: 2700, text: `${Math.round(total * 1.84)} papers found; ${total} relevant after screening` },
    { t: 3400, text: 'Estimated how much of the literature the two searches found' },
    { t: 5600, text: 'Reading accuracy checked on a hand-labelled sample' },
    { t: 8800, text: `${gaps.length} unstudied combinations; the top ${Math.min(gaps.length, 6)} go to checking` },
    ...gaps.slice(0, 6).map((g, i) => ({ t: 9900 + i * 560, text: `Checked “${g.title}”: ${g.verdict === 'open' ? 'still open' : 'partly open'}` })),
    { t: 14800, text: 'Reports written. The map is ready.' },
  ]
    .filter((l) => l.t <= elapsed)
    .reverse()
    .slice(0, 7)
    .map((l) => ({ key: l.t, text: l.text }));

  return (
    <BuildView
      p={p}
      current={current}
      done={done}
      fillOf={phase}
      found={found}
      mapped={mapped}
      possible={showGaps ? gaps.length : null}
      checked={current >= 3 ? verified.length : null}
      years={years}
      byYear={byYear}
      maxYear={maxYear}
      log={log}
      counts={counts}
      gapsByCell={gapsByCell}
      bandOf={bandOf}
      openCount={gaps.filter((g) => g.verdict === 'open').length}
      totalGaps={gaps.length}
    />
  );
}

interface ViewProps {
  p: Project;
  current: number;
  done: boolean;
  fillOf: (stage: number) => number;
  found: number;
  mapped: number;
  possible: number | null;
  checked: number | null;
  years: number[];
  byYear: number[];
  maxYear: number;
  log: Array<{ key: string | number; text: string }>;
  counts: Map<string, number>;
  gapsByCell: Map<string, Gap>;
  bandOf: (g: Gap) => GapBand | null;
  openCount: number;
  totalGaps: number;
  error?: { message: string; onRetry: () => void; busy: boolean };
  stuck?: boolean;
}

function BuildView({ p, stuck, current, done, fillOf, found, mapped, possible, checked, years, byYear, maxYear, log, counts, gapsByCell, bandOf, openCount, totalGaps, error }: ViewProps) {
  const [xDim, yDim] = p.dims;

  return (
    <div className="build">
      <header className="build-head">
        <span className="t-label">{done ? 'Map ready' : 'Step 2 of 3 · Building the map'}</span>
        <h1 className="t-display build-title">{p.topic}</h1>
      </header>

      <ol className="stages" aria-label="Build progress">
        {STAGES.map((s, i) => (
          <li key={s.id} className={`stage-step ${i < current ? 'is-done' : i === current ? 'is-now' : ''}`} aria-current={i === current ? 'step' : undefined}>
            <span className="stage-bar">
              <span className="stage-fill" style={{ transform: `scaleX(${i < current ? 1 : i === current ? fillOf(i) : 0})` }} />
            </span>
            <span className="stage-name">{s.name}</span>
            {i === current && <span className="stage-doing">{s.doing}</span>}
          </li>
        ))}
      </ol>

      <div className="build-grid">
        <section className="build-left" aria-label="Progress">
          <dl className="counters">
            <div>
              <dt>Papers found</dt>
              <dd className="t-data">{found.toLocaleString()}</dd>
            </div>
            <div>
              <dt>Papers mapped</dt>
              <dd className="t-data">{mapped.toLocaleString()}</dd>
            </div>
            <div>
              <dt>Possible gaps</dt>
              <dd className="t-data">{possible ?? '—'}</dd>
            </div>
            <div>
              <dt>Checked for prior work</dt>
              <dd className="t-data counter-mag">{checked ?? '—'}</dd>
            </div>
          </dl>

          <figure className="years-chart">
            <figcaption className="t-label">Papers by year of publication</figcaption>
            <div className="years-bars" role="img" aria-label="Papers mapped per publication year">
              {years.map((y, i) => (
                <div key={y} className="year-col">
                  <span className="year-bar" style={{ height: `${(byYear[i] / maxYear) * 100}%` }} />
                  <span className="year-label t-data">{String(y).slice(2)}</span>
                </div>
              ))}
            </div>
          </figure>

          <div className="log" aria-live="polite">
            <span className="t-label">Progress notes</span>
            <ul>
              {log.map((l) => (
                <li key={l.key} className="t-data">
                  {l.text}
                </li>
              ))}
            </ul>
          </div>
        </section>

        <section className="build-map panel" aria-label="Live map">
          <FieldMap
            xDim={xDim}
            yDim={yDim}
            counts={counts}
            gapsByCell={gapsByCell}
            bandOf={bandOf}
            animate={false}
            label={`${p.topic}: map being built`}
          />
          {error && !done && (
            <div className="build-done" role="alert">
              <p>{error.message}</p>
              <button className="btn btn-primary btn-lg" onClick={error.onRetry} disabled={error.busy}>
                Try again
              </button>
            </div>
          )}
          {stuck && !done && !error && (
            <div className="build-done" role="status">
              <p>The map is ready. Reload the page to open it.</p>
              <a href={`/p/${p.id}`} className="btn btn-primary btn-lg">
                Reload
              </a>
            </div>
          )}
          {done && (
            <div className="build-done">
              <p>
                <strong>{openCount} gaps</strong> are still open after checking for prior work, out of {totalGaps} possible gaps.
              </p>
              <Link to={`/p/${p.id}`} className="btn btn-primary btn-lg">
                Open the map <Icon name="forward" />
              </Link>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

type Live = {
  current: number;
  found?: number;
  mapped?: number;
  gaps?: number;
  checked?: number;
  years: Record<string, number>;
  cells?: { x: string; y: string; counts: Record<string, number> };
  log: Array<{ key: number; text: string }>;
  error?: string;
  stuck?: boolean;
};
const FRESH: Live = { current: 0, years: {}, log: [] };

/** Build screen driven by the server's event stream. */
function ApiBuild() {
  const { id } = useParams();
  const { p, state, retry } = useProject(id);
  const { loadProject, startBuild } = useStore();
  const [live, setLive] = useState<Live>(FRESH);
  const [run, setRun] = useState(0);
  const [retrying, setRetrying] = useState(false);
  const logKey = useRef(0);
  const building = p?.status === 'building';

  useEffect(() => {
    if (!id || !building) return;
    const note = (text: string) => setLive((l) => ({ ...l, log: [{ key: logKey.current++, text }, ...l.log].slice(0, 7) }));
    let closed = false;
    const stop = openBuildEvents(id, {
      stage: (d) => {
        const i = STAGES.findIndex((s) => s.id === d.uiStage);
        if (i >= 0 && d.state === 'running') setLive((l) => ({ ...l, current: Math.max(l.current, i) }));
      },
      counters: (d) => setLive((l) => ({ ...l, ...d })),
      years: (d) => setLive((l) => ({ ...l, years: d.counts })),
      cells: (d) => setLive((l) => ({ ...l, cells: d })),
      log: (d) => note(d.text),
      done: () => {
        void (async () => {
          // The server says the build is done; the project can lag a moment. Try three more times.
          for (let i = 0; i < 4 && !closed; i++) {
            if (i) await new Promise((r) => setTimeout(r, 1000));
            try {
              if ((await api.getProject(id)).status === 'ready') return void (await loadProject(id, true));
            } catch {
              /* try again */
            }
          }
          if (!closed) setLive((l) => ({ ...l, stuck: true }));
        })();
      },
      error: (d) => setLive((l) => ({ ...l, error: d.message })),
      lost: () => setLive((l) => ({ ...l, error: NETWORK_ERROR })),
    });
    return () => {
      closed = true;
      stop();
    };
  }, [id, building, run]);

  // A finished map: show the build's own totals (papers found, gaps checked), not the map's.
  const ready = p?.status === 'ready';
  useEffect(() => {
    if (!id || !ready) return;
    api
      .getBuild(id)
      .then((job) => setLive((l) => ({ ...job.counters, ...l })))
      .catch(() => {
        /* totals fall back to the map's own counts */
      });
  }, [id, ready]);

  const pending = pendingView(state, retry);
  if (pending) return pending;
  if (!p) return null;
  if (p.status === 'scoping') return <Navigate to={`/p/${p.id}/scope`} replace />;

  const [xDim, yDim] = p.dims;
  const done = p.status === 'ready';
  const current = done ? STAGES.length : live.current;

  const years = Array.from({ length: p.window[1] - p.window[0] + 1 }, (_, i) => p.window[0] + i);
  let byYear: number[];
  let counts: Map<string, number>;
  const gapsByCell = new Map<string, Gap>();
  let found = live.found ?? 0;
  let mapped = live.mapped ?? 0;
  let possible: number | null = live.gaps ?? null;
  let checked: number | null = live.checked ?? null;
  let bandOf = (_: Gap): GapBand | null => null;
  const open = p.gaps.filter((g) => g.verdict === 'open').length;

  if (done) {
    byYear = years.map((y) => p.papers.filter((x) => x.year === y).length);
    counts = countCells(p.papers, xDim.id, yDim.id);
    for (const g of p.gaps)
      if (g.verdict !== 'closed' && g.cell?.[xDim.id] && g.cell?.[yDim.id]) gapsByCell.set(cellKey(g.cell[xDim.id], g.cell[yDim.id]), g);
    bandOf = gapBand;
    found = Math.max(found, p.papers.length);
    mapped = p.papers.length;
    possible = live.gaps ?? p.gaps.length;
    checked = live.checked ?? p.gaps.filter((g) => g.verdict !== 'unverified').length;
  } else {
    byYear = years.map((y) => live.years[String(y)] ?? 0);
    const c = live.cells;
    counts = new Map(c && c.x === xDim.id && c.y === yDim.id ? Object.entries(c.counts) : []);
  }
  const maxYear = Math.max(1, ...byYear);
  const log = live.log.length ? live.log : done ? [{ key: 0, text: 'The map is ready.' }] : [];

  const onRetry = async () => {
    setRetrying(true);
    try {
      await startBuild(p.id);
      logKey.current = 0;
      setLive(FRESH);
      setRun((r) => r + 1);
    } catch (e) {
      setLive((l) => ({ ...l, error: e instanceof Error ? e.message : NETWORK_ERROR }));
    } finally {
      setRetrying(false);
    }
  };

  return (
    <BuildView
      p={p}
      current={current}
      done={done}
      fillOf={() => 0.5}
      found={found}
      mapped={mapped}
      possible={possible}
      checked={checked}
      years={years}
      byYear={byYear}
      maxYear={maxYear}
      log={log}
      counts={counts}
      gapsByCell={gapsByCell}
      bandOf={bandOf}
      openCount={open}
      totalGaps={p.gaps.length}
      stuck={live.stuck && !done}
      error={live.error ? { message: live.error, onRetry, busy: retrying } : undefined}
    />
  );
}
