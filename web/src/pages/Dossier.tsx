import { useMemo, useState, type FormEvent } from 'react';
import { Link, useParams } from 'react-router-dom';
import { FieldMap, cellRef } from '../components/FieldMap';
import { Icon } from '../components/Icon';
import { KIND_LABEL, KindGlyph, VerdictStamp, pct } from '../components/Marks';
import { cellKey, countCells, gapProbability } from '../data/generate';
import { pendingView } from '../components/Pending';
import { QuestionCard } from '../components/QuestionCard';
import { QuickReplies } from '../components/QuickReplies';
import { api } from '../api/client';
import { askAssistant } from '../data/assistant';
import { answerText, type Question } from '../data/conversation';
import { downloadFromUrl, downloadGapLocal, references } from '../data/exportGap';
import { useStore } from '../data/store';
import { useProject } from '../data/useProject';
import type { Gap } from '../data/types';
import { fmtDate } from './Home';
import { NotFound } from './NotFound';
import './dossier.css';

const DISMISS_REASONS = ['I already knew about it', 'It is outside my scope', 'The gap is wrong'];

const NOT_INTERESTING: Question = {
  id: 'not-interesting',
  kind: 'single',
  prompt: 'What makes it not interesting?',
  why: 'Your reason helps rank gaps better.',
  options: ['Too narrow to matter', 'Not a meaningful combination', 'Already common practice', 'Out of scope for me'].map((label) => ({ id: label, label })),
  allowOther: true,
  allowSkip: false,
};

function Likelihood({ g }: { g: Gap }) {
  const p = gapProbability(g);
  if (g.verdict === 'unverified' || !g.confidence || p === null) {
    return (
      <div className="likelihood">
        <h2 className="t-label">How likely is it still open?</h2>
        <p className="lk-empty">
          Not checked yet. This gap ranked below the ten that were checked against the literature, so nobody has looked for papers that
          might already fill it.
        </p>
      </div>
    );
  }
  const c = g.confidence;
  return (
    <div className="likelihood">
      <h2 className="t-label">How likely is it still open?</h2>
      <p className="lk-figure">
        <span className="lk-num t-data">{pct(p)}</span>
        <span className="lk-word">{g.closedBy ? 'already addressed' : p > 0.75 ? 'likely open' : p > 0.5 ? 'probably open' : 'uncertain'}</span>
      </p>
      <div className="lk-scale" aria-hidden>
        <span className="lk-fill" style={{ width: pct(p) }} />
        <span className="lk-tick" style={{ left: '50%' }} />
        <span className="lk-tick" style={{ left: '75%' }} />
      </div>
      <div className="lk-scale-labels" aria-hidden>
        <span>0%</span>
        <span>50%</span>
        <span>100%</span>
      </div>
      {g.closedBy ? (
        <p className="lk-text">A published paper fills this gap, so the estimate no longer applies.</p>
      ) : (
        <>
          <p className="lk-text t-read">
            The searches found an estimated <b>{pct(c.coverage)}</b> of the relevant literature, and papers{' '}
            {c.extractionMeasured === false ? (
              <>
                are assumed to be read correctly <b>{pct(c.extraction)}</b> of the time (not yet measured on a hand-checked sample).
              </>
            ) : (
              <>
                were read correctly <b>{pct(c.extraction)}</b> of the time on a hand-checked sample.
              </>
            )}{' '}
            Of the <b>{c.papersChecked}</b> candidate papers examined, none
            fills the gap.
          </p>
          <details className="lk-details">
            <summary>How this is calculated</summary>
            <p>
              The chance that a filling paper would have been caught is coverage × reading accuracy ={' '}
              <span className="t-data">{(c.coverage * c.extraction).toFixed(2)}</span>. With a prior of{' '}
              <span className="t-data">{c.prior.toFixed(2)}</span> that gaps of this kind are already filled, Bayes’ rule gives
            </p>
            <p className="lk-formula">P(open) = (1 − π) / ((1 − π) + π (1 − d))</p>
          </details>
        </>
      )}
    </div>
  );
}

export function Dossier() {
  const { id, gapId } = useParams();
  const { flags, toggleWatch, dismissGap, restoreGap, challengeGap, mode } = useStore();
  const { p, state, retry } = useProject(id);
  const g = p?.gaps.find((x) => x.id === gapId);
  const [panel, setPanel] = useState<'none' | 'challenge' | 'dismiss' | 'uninteresting'>('none');
  const [doi, setDoi] = useState('');
  const [doiError, setDoiError] = useState('');

  const where = useMemo(() => {
    if (!p || !g?.cell || Object.keys(g.cell).length !== 2) return null;
    const [xId, yId] = Object.keys(g.cell);
    const xDim = p.dims.find((d) => d.id === xId);
    const yDim = p.dims.find((d) => d.id === yId);
    if (!xDim || !yDim) return null;
    const key = cellKey(g.cell[xId], g.cell[yId]);
    const c = xDim.values.findIndex((v) => v.id === g.cell?.[xId]);
    const r = yDim.values.findIndex((v) => v.id === g.cell?.[yId]);
    return { xDim, yDim, key, ref: cellRef(c, r), counts: countCells(p.papers, xId, yId) };
  }, [p, g]);

  const pending = pendingView(state, retry, 'the gap report');
  if (pending) return pending;
  if (!p || !g) return <NotFound />;

  const watched = !!flags.watched[g.id];
  const dismissed = flags.dismissed[g.id];
  const challenge = flags.challenges[g.id];
  const events = p.events.filter((e) => e.gapId === g.id);
  const prob = gapProbability(g);
  const { refs, closedBy: closedRef, quotes: quoteRefs, rebuttal: rebuttalRef } = references(g);
  const showStudy = g.verdict !== 'closed' && g.verdict !== 'unverified';
  let section = 0;
  const next = () => ++section;

  function submitChallenge(e: FormEvent) {
    e.preventDefault();
    if (!/^10\.\d{4,9}\/\S+$/.test(doi.trim())) {
      setDoiError('Enter a DOI, for example 10.18653/v1/2024.acl-long.123.');
      return;
    }
    challengeGap(g!.id, doi.trim());
    setPanel('none');
  }

  return (
    <article className="report">
      <Link to={`/p/${p.id}`} className="btn btn-ghost back">
        <Icon name="back" /> {p.topic}
      </Link>

      <header className="report-head">
        <div className="report-kicker">
          <span className="t-label">Gap report</span>
          <span className="report-kind">
            <KindGlyph kind={g.kind} size={16} /> {KIND_LABEL[g.kind]}
          </span>
          {where && <span className="report-ref">cell {where.ref}</span>}
          {p.demo && <span className="demo-pill">Demo data</span>}
        </div>
        <h1 className="t-display report-title">{g.title}</h1>

        <div className="abstract">
          <p className="t-read">
            <span className="abstract-label">Abstract.</span> {g.claim}{' '}
            {g.closedBy
              ? 'A paper published since the map was built now addresses it.'
              : prob !== null
                ? `After searching for papers that already address it, we estimate a ${pct(prob)} chance that it is still open.`
                : 'It has not been checked against the literature yet.'}
          </p>
          <div className="abstract-foot">
            <VerdictStamp verdict={g.verdict} size="lg" />
            <span className="spacer" />
            <button className="btn" aria-pressed={watched} onClick={() => toggleWatch(g.id)}>
              <Icon name="eye" /> {watched ? 'Watching' : 'Watch'}
            </button>
            <button className="btn" aria-expanded={panel === 'challenge'} onClick={() => setPanel(panel === 'challenge' ? 'none' : 'challenge')}>
              <Icon name="flag" /> Challenge
            </button>
            <details className="export-menu">
              <summary className="btn">
                <Icon name="download" /> Export
              </summary>
              <div className="export-list">
                {(['md', 'bib'] as const).map((f) => (
                  <button
                    key={f}
                    className="btn btn-ghost"
                    onClick={(e) => {
                      if (mode === 'api') downloadFromUrl(api.exportUrl(g.id, f));
                      else downloadGapLocal(p, g, f);
                      e.currentTarget.closest('details')?.removeAttribute('open');
                    }}
                  >
                    {f === 'md' ? 'Download report (Markdown)' : 'Download references (BibTeX)'}
                  </button>
                ))}
              </div>
            </details>
            {dismissed ? (
              <button className="btn btn-ghost" onClick={() => restoreGap(g.id)}>
                <Icon name="undo" /> Restore
              </button>
            ) : (
              <button className="btn btn-ghost" aria-expanded={panel === 'dismiss'} onClick={() => setPanel(panel === 'dismiss' ? 'none' : 'dismiss')}>
                Dismiss
              </button>
            )}
          </div>
        </div>

        {!dismissed && (
          <QuickReplies
            label="What do you think of this gap?"
            items={[
              { label: 'I know a paper that covers this', pressed: panel === 'challenge', onClick: () => setPanel(panel === 'challenge' ? 'none' : 'challenge') },
              { label: 'Not interesting', pressed: panel === 'uninteresting', onClick: () => setPanel(panel === 'uninteresting' ? 'none' : 'uninteresting') },
              { label: 'Why is it still open?', onClick: () => askAssistant('Why is it still open?') },
              { label: 'How could I narrow it?', onClick: () => askAssistant('How could I narrow it?') },
            ]}
          />
        )}
        {panel === 'uninteresting' && (
          <div className="drawer">
            <QuestionCard
              compact
              question={NOT_INTERESTING}
              submitLabel="Dismiss this gap"
              autoFocus
              onSubmit={(a) => {
                dismissGap(g.id, answerText(NOT_INTERESTING, a));
                setPanel('none');
              }}
            />
          </div>
        )}
        {panel === 'challenge' && (
          <form className="drawer" onSubmit={submitChallenge}>
            <label htmlFor="doi" className="drawer-label">
              Do you know a paper that already fills this gap? Give its DOI and it will be read and checked against the gap.
            </label>
            <div className="drawer-row">
              <input
                id="doi"
                className="input"
                placeholder="10.18653/v1/2024.acl-long.123"
                value={doi}
                onChange={(e) => {
                  setDoi(e.target.value);
                  setDoiError('');
                }}
                autoFocus
              />
              <button className="btn btn-primary" type="submit">
                Check this paper
              </button>
            </div>
            {doiError && (
              <p className="drawer-error" role="alert">
                {doiError}
              </p>
            )}
          </form>
        )}
        {panel === 'dismiss' && (
          <div className="drawer">
            <span className="drawer-label">Why are you dismissing it? Your reason helps rank gaps better.</span>
            <div className="drawer-row">
              {DISMISS_REASONS.map((r) => (
                <button
                  key={r}
                  className="btn"
                  onClick={() => {
                    dismissGap(g.id, r);
                    setPanel('none');
                  }}
                >
                  {r}
                </button>
              ))}
            </div>
          </div>
        )}
        {dismissed && <p className="notice">Dismissed: {dismissed.toLowerCase()}. It is hidden from the map until you restore it.</p>}
        {challenge && (
          <p className={`notice ${challenge.state === 'checking' ? 'is-busy' : ''}`} role="status">
            {challenge.state === 'checking' ? `Reading the paper with DOI ${challenge.doi}…` : challenge.outcome}
          </p>
        )}
      </header>

      <div className="report-grid">
        <div className="report-body t-read">
          {g.closedBy && (
            <section className="closed-by">
              <h2 className="report-h">Addressed by</h2>
              <p>
                {g.closedBy.why} <sup className="cite">[{closedRef}]</sup>
              </p>
            </section>
          )}

          <section>
            <h2 className="report-h">
              <span className="report-n">{next()}.</span> Evidence from the map
            </h2>
            <ul className="grounds">
              {g.grounds.map((x) => (
                <li key={x}>{x}</li>
              ))}
            </ul>
            {where && (
              <figure className="where">
                <FieldMap
                  xDim={where.xDim}
                  yDim={where.yDim}
                  counts={where.counts}
                  gapsByCell={new Map([[where.key, g]])}
                  pOf={gapProbability}
                  selected={where.key}
                  compact
                  animate={false}
                  label={`Position of this gap in the ${where.yDim.name} against ${where.xDim.name} map`}
                />
                <figcaption className="t-caption">
                  <b>Figure 1.</b> {where.yDim.name} against {where.xDim.name.toLowerCase()}. The gap (cell {where.ref}, outlined in red) sits
                  between well-studied neighbours; darker cells hold more papers.
                </figcaption>
              </figure>
            )}
          </section>

          <section>
            <h2 className="report-h">
              <span className="report-n">{next()}.</span> Why it matters
            </h2>
            <p>{g.warrant}</p>
          </section>

          {g.quotes.length > 0 && (
            <section>
              <h2 className="report-h">
                <span className="report-n">{next()}.</span> What authors have written
              </h2>
              {g.quotes.map((q, i) => (
                <blockquote key={q.span[0]} className="quote">
                  <p>
                    “{q.text}” <sup className="cite">[{quoteRefs[i]}]</sup>
                  </p>
                  <footer>
                    {q.authors} ({q.year}), {q.section.toLowerCase()} section.{' '}
                    <span className="quote-span" title={`Characters ${q.span[0].toLocaleString()} to ${q.span[1].toLocaleString()} of the source text`}>
                      Verified quotation
                    </span>
                  </footer>
                </blockquote>
              ))}
            </section>
          )}

          {g.rebuttal && (
            <section>
              <h2 className="report-h">
                <span className="report-n">{next()}.</span> Closest prior work
              </h2>
              <p>
                {g.rebuttal.authors} ({g.rebuttal.year}) <sup className="cite">[{rebuttalRef}]</sup> come closest. {g.rebuttal.why}
              </p>
            </section>
          )}

          {showStudy && (
            <>
              <section>
                <h2 className="report-h">
                  <span className="report-n">{next()}.</span> Proposed research question
                </h2>
                <p className="rq">{g.question}</p>
              </section>

              <section>
                <h2 className="report-h">
                  <span className="report-n">{next()}.</span> A minimal study
                </h2>
                <table className="study">
                  <tbody>
                    <tr>
                      <th scope="row">Data</th>
                      <td>{g.study.data}</td>
                    </tr>
                    <tr>
                      <th scope="row">Method</th>
                      <td>{g.study.method}</td>
                    </tr>
                    <tr>
                      <th scope="row">Baseline</th>
                      <td>{g.study.baseline}</td>
                    </tr>
                    <tr>
                      <th scope="row">Measure</th>
                      <td>{g.study.metric}</td>
                    </tr>
                  </tbody>
                </table>
              </section>
            </>
          )}

          {refs.length > 0 && (
            <section className="refs">
              <h2 className="report-h">References</h2>
              <ol>
                {refs.map((r) => (
                  <li key={r.n}>
                    {r.authors} ({r.year}). <i>{r.title}</i>.
                  </li>
                ))}
              </ol>
            </section>
          )}
        </div>

        <aside className="report-side">
          <Likelihood g={g} />
          <dl className="side-facts">
            <div>
              <dt>Strength of the gap signal</dt>
              <dd className="t-data">{pct(g.detectorScore)}</dd>
            </div>
            <div>
              <dt>Feasibility</dt>
              <dd className="t-data">{pct(g.feasibility)}</dd>
            </div>
            <div>
              <dt>First found</dt>
              <dd>{fmtDate(g.detectedOn)}</dd>
            </div>
          </dl>
          {events.length > 0 && (
            <div className="history">
              <h2 className="t-label">History</h2>
              <ol>
                {events.map((e) => (
                  <li key={e.date}>
                    <span className="history-date">{fmtDate(e.date)}</span>
                    <span>{e.text}</span>
                  </li>
                ))}
              </ol>
            </div>
          )}
        </aside>
      </div>
    </article>
  );
}
