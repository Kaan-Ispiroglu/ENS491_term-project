import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { FieldMap } from '../components/FieldMap';
import { Icon } from '../components/Icon';
import { cellKey, countCells, detectEmptyCells, gapProbability } from '../data/generate';
import { materialize, useStore } from '../data/store';
import type { Gap } from '../data/types';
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

export function Build() {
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
  const pOf = (g: Gap) => (verified.includes(g) ? gapProbability(g) : null);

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
    .slice(0, 7);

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
              <span className="stage-fill" style={{ transform: `scaleX(${i < current ? 1 : i === current ? phase(i) : 0})` }} />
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
              <dd className="t-data">{showGaps ? gaps.length : '—'}</dd>
            </div>
            <div>
              <dt>Checked for prior work</dt>
              <dd className="t-data counter-mag">{current >= 3 ? verified.length : '—'}</dd>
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
                <li key={l.t} className="t-data">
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
            pOf={pOf}
            animate={false}
            label={`${p.topic}: map being built`}
          />
          {done && (
            <div className="build-done">
              <p>
                <strong>{gaps.filter((g) => g.verdict === 'open').length} gaps</strong> are still open after checking for prior work, out of{' '}
                {gaps.length} possible gaps.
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
