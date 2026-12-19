import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { api } from '../api/client';
import { Icon } from '../components/Icon';
import { QuestionCard } from '../components/QuestionCard';
import { answerText, type Answer, type Conversation as Convo, type ScopeSummary } from '../data/conversation';
import { demoConversation } from '../data/demoConversation';
import { DEMO } from '../config';
import { useStore } from '../data/store';
import type { Goal } from '../data/types';
import './new.css';
import './conversation.css';

const EXAMPLES = [
  'Hallucination detection in large language models',
  'Microplastic uptake in freshwater fish',
  'Federated learning for clinical imaging',
  'Heat-pump retrofits in social housing',
];
const EXPECTED = 5;
const GOAL_LABEL: Record<Goal, string> = { thesis: 'A thesis topic', grant: 'A grant proposal', 'related-work': 'A related-work section' };

const remote = {
  start: (t: string) => (DEMO ? demoConversation.start(t) : api.startConversation(t)),
  get: (id: string) => (DEMO ? demoConversation.get(id) : api.getConversation(id)),
  answer: (id: string, q: string, a: Answer) => (DEMO ? demoConversation.answer(id, q, a) : api.answerQuestion(id, q, a)),
};

const message = (e: unknown) => (e instanceof Error && e.message ? e.message : 'Could not reach the server.');

/** What happens after each answer, so a longer wait is never silent. */
const WORKING: Record<string, string> = {
  scope: 'Counting papers for the topic you chose…',
  goal: 'Counting papers per year of publication…',
  window: 'Proposing dimensions and checking each one against 20 abstracts. This can take half a minute.',
  dims: 'Looking for kinds of papers you may want to leave out…',
  exclude: 'Putting your map together…',
};

export function Conversation() {
  const [params, setParams] = useSearchParams();
  const resumeId = params.get('project');
  const nav = useNavigate();
  const store = useStore();

  const [topic, setTopic] = useState('');
  const [conv, setConv] = useState<Convo | null>(null);
  const [phase, setPhase] = useState<'topic' | 'starting' | 'loading' | 'ready'>(resumeId ? 'loading' : 'topic');
  const [editing, setEditing] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [answering, setAnswering] = useState<string | null>(null);
  const [error, setError] = useState<{ text: string; retry: () => void } | null>(null);
  const [finishing, setFinishing] = useState<'build' | 'scope' | null>(null);
  const tail = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!resumeId || conv?.projectId === resumeId) return;
    let live = true;
    setPhase('loading');
    setError(null);
    remote
      .get(resumeId)
      .then((c) => {
        if (!live) return;
        setConv(c);
        setPhase('ready');
      })
      .catch((e) => {
        if (!live) return;
        setPhase('topic');
        setError({ text: message(e), retry: () => setParams({}, { replace: true }) });
      });
    return () => {
      live = false;
    };
  }, [resumeId]);

  useEffect(() => {
    if (phase === 'ready') tail.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [conv?.next, editing, phase]);

  async function start(e?: FormEvent) {
    e?.preventDefault();
    const t = topic.trim();
    if (t.length < 6) {
      setError({ text: 'Describe the area in a few words, for example “federated learning for clinical imaging”.', retry: () => setError(null) });
      return;
    }
    setError(null);
    setPhase('starting');
    try {
      const c = await remote.start(t);
      setConv(c);
      setPhase('ready');
      setParams({ project: c.projectId }, { replace: true });
    } catch (err) {
      setPhase('topic');
      setError({ text: message(err), retry: () => void start() });
    }
  }

  async function answer(questionId: string, a: Answer) {
    if (!conv || busy) return;
    setBusy(true);
    setAnswering(questionId);
    setError(null);
    try {
      const c = await remote.answer(conv.projectId, questionId, a);
      setConv(c);
      setEditing(null);
    } catch (err) {
      setError({ text: message(err), retry: () => void answer(questionId, a) });
    }
    setBusy(false);
    setAnswering(null);
  }

  async function finish(mode: 'build' | 'scope') {
    if (!conv?.summary || finishing) return;
    setFinishing(mode);
    setError(null);
    try {
      let id: string;
      if (DEMO) {
        const s = demoConversation.summary(conv.projectId);
        id = await store.createProject(s.topic, s.goal, s.window);
        await store.updateDims(id, s.dims);
      } else {
        id = (await api.finishConversation(conv.projectId)).id;
        await store.loadProject(id, true);
        store.reloadList();
      }
      if (mode === 'build') {
        await store.startBuild(id);
        nav(`/p/${id}/build`);
      } else nav(`/p/${id}/scope`);
    } catch (err) {
      setError({ text: message(err), retry: () => void finish(mode) });
      setFinishing(null);
    }
  }

  if (phase === 'topic' || phase === 'starting') {
    const starting = phase === 'starting';
    return (
      <div className="convo convo-topic">
        <span className="t-label">New map</span>
        <form onSubmit={start} noValidate className="convo-topic-form">
          {/* The page's title is also the input's label: the h1 gives screen readers a heading
              to land on, the label keeps clicking the question focusing the input. */}
          <h1>
            <label htmlFor="scope-topic" className="t-display convo-q">
              What area do you want to map?
            </label>
          </h1>
          <input
            id="scope-topic"
            className="convo-topic-input t-read"
            placeholder="e.g. hallucination detection in large language models"
            value={topic}
            onChange={(e) => {
              setTopic(e.target.value);
              setError(null);
            }}
            disabled={starting}
            autoFocus
            autoComplete="off"
          />
          {error && (
            <p className="new-error" role="alert">
              {error.text}{' '}
              {error.text.startsWith('Describe') ? null : (
                <button type="button" className="convo-link" onClick={error.retry}>
                  Try again
                </button>
              )}
            </p>
          )}
          {starting ? (
            <p className="convo-working" role="status">
              <span className="convo-spinner" aria-hidden="true" />
              Looking at what has been published on this…
            </p>
          ) : (
            <>
              <div className="new-examples">
                <span className="t-label">Try</span>
                {EXAMPLES.map((ex) => (
                  <button type="button" key={ex} className="chip" onClick={() => setTopic(ex)}>
                    {ex}
                  </button>
                ))}
              </div>
              <div className="new-actions">
                <button type="submit" className="btn btn-primary btn-lg">
                  Start <Icon name="forward" />
                </button>
                <Link to="/new/manual" className="convo-link">
                  Skip to manual setup
                </Link>
              </div>
            </>
          )}
        </form>
      </div>
    );
  }

  if (phase === 'loading' || !conv) {
    return (
      <div className="convo convo-topic">
        <p className="convo-working" role="status">
          <span className="convo-spinner" aria-hidden="true" />
          Opening your conversation…
        </p>
      </div>
    );
  }

  const editIndex = editing ? conv.questions.findIndex((q) => q.id === editing) : -1;

  return (
    <div className="convo">
      <header className="convo-head">
        <Link to="/" className="btn btn-ghost back">
          <Icon name="back" /> Maps
        </Link>
        <span className="t-label">New map · a few questions</span>
        <p className="convo-based">
          Based on <strong className="t-data">{conv.sample.size}</strong> papers found in a first search.
        </p>
      </header>

      <ol className="convo-list">
        {conv.questions.map((q, i) => {
          const a = conv.answers[q.id];
          const isOpen = editing === q.id || (!editing && conv.next === q.id);
          const stale = editIndex >= 0 && i > editIndex;
          if (isOpen) {
            const total = Math.max(EXPECTED, i + 1);
            return (
              <li key={q.id + (a ? '-edit' : '')} className="convo-item">
                <QuestionCard
                  question={q}
                  initial={editing === q.id ? a : undefined}
                  step={`${i + 1} of ${total}`}
                  busy={busy}
                  autoFocus
                  submitLabel={editing === q.id ? 'Update answer' : 'Continue'}
                  onSubmit={(ans) => void answer(q.id, ans)}
                />
                {busy && answering === q.id && WORKING[q.id] && (
                  <p className="convo-working" role="status">
                    {WORKING[q.id]}
                  </p>
                )}
                {editing === q.id && (
                  <p className="convo-warn">
                    Changing this answer will ask the questions after it again.{' '}
                    <button type="button" className="convo-link" disabled={busy} onClick={() => setEditing(null)}>
                      Keep my answer
                    </button>
                  </p>
                )}
              </li>
            );
          }
          if (!a) return null;
          return (
            <li key={q.id} className={`convo-item convo-row${stale ? ' is-stale' : ''}`}>
              <span className="convo-row-prompt">{q.prompt}</span>
              <strong className="convo-row-answer">{answerText(q, a)}</strong>
              <button type="button" className="btn btn-ghost convo-change" disabled={busy} aria-label={`Change answer: ${q.prompt}`} onClick={() => setEditing(q.id)}>
                Change
              </button>
            </li>
          );
        })}
        {!editing && conv.next === null && conv.summary && (
          <li className="convo-item">
            <Summary s={conv.summary} finishing={finishing} onFinish={finish} />
          </li>
        )}
      </ol>

      {error && (
        <p className="new-error convo-error" role="alert">
          {error.text}{' '}
          <button type="button" className="convo-link" onClick={error.retry}>
            Try again
          </button>
        </p>
      )}
      <div ref={tail} />
    </div>
  );
}

function Summary({ s, finishing, onFinish }: { s: ScopeSummary; finishing: 'build' | 'scope' | null; onFinish: (m: 'build' | 'scope') => void }) {
  const root = useRef<HTMLElement>(null);
  useEffect(() => {
    root.current?.focus({ preventScroll: true });
  }, []);
  const ok = s.dims.length >= 2;
  return (
    <section ref={root} tabIndex={-1} className="summary" aria-labelledby="summary-title">
      <span className="t-label">Your map</span>
      <h2 id="summary-title" className="t-display summary-title">
        {s.topic}
      </h2>
      <dl className="summary-facts">
        <div>
          <dt className="t-label">Purpose</dt>
          <dd>{GOAL_LABEL[s.goal] ?? s.goal}</dd>
        </div>
        <div>
          <dt className="t-label">Years</dt>
          <dd className="t-data">
            {s.window[0]} to {s.window[1]}
          </dd>
        </div>
        <div>
          <dt className="t-label">Papers</dt>
          <dd className="t-data">about {s.estimatedPapers.toLocaleString('en')}</dd>
        </div>
        <div>
          <dt className="t-label">Left out</dt>
          <dd>{s.exclude.length ? s.exclude.join(', ') : 'Nothing'}</dd>
        </div>
      </dl>

      <span className="t-label">Dimensions</span>
      <ul className="summary-dims">
        {s.dims.map((d) => {
          const f = s.dimFill[d.id];
          return (
            <li key={d.id}>
              <div className="summary-dim-head">
                <strong>{d.name}</strong>
                {f !== undefined && <span className="t-data summary-fill-text">stated in {Math.round(f * 100)}% of abstracts</span>}
              </div>
              <span className="summary-values">{d.values.map((v) => v.label).join(' · ')}</span>
              {f !== undefined && (
                <span className="summary-fill" role="img" aria-label={`Stated in ${Math.round(f * 100)}% of abstracts`}>
                  <span style={{ width: `${Math.round(f * 100)}%` }} />
                </span>
              )}
            </li>
          );
        })}
      </ul>

      {s.notes.length > 0 && (
        <ul className="summary-notes">
          {s.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}

      <div className="summary-actions">
        <button type="button" className="btn btn-primary btn-lg" disabled={!ok || finishing !== null} onClick={() => onFinish('build')}>
          {finishing === 'build' ? 'Starting…' : 'Build the map'} <Icon name="forward" />
        </button>
        <button type="button" className="btn" disabled={finishing !== null} onClick={() => onFinish('scope')}>
          {finishing === 'scope' ? 'Opening…' : 'Adjust dimensions by hand'}
        </button>
      </div>
    </section>
  );
}
