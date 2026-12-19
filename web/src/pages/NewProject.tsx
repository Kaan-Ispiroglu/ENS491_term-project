import { useState, type FormEvent } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Icon } from '../components/Icon';
import { useStore } from '../data/store';
import type { Goal } from '../data/types';
import './new.css';

const GOALS: Array<{ id: Goal; label: string; hint: string }> = [
  { id: 'thesis', label: 'Thesis topic', hint: 'Favours narrow gaps you can close in a year with public data.' },
  { id: 'grant', label: 'Grant proposal', hint: 'Favours gaps with large, growing neighbourhoods.' },
  { id: 'related-work', label: 'Related-work section', hint: 'Favours coverage: every dense area and who works there.' },
];

const EXAMPLES = [
  'Hallucination detection in large language models',
  'Microplastic uptake in freshwater fish',
  'Federated learning for clinical imaging',
  'Heat-pump retrofits in social housing',
];

const THIS_YEAR = new Date().getFullYear();

export function NewProject() {
  const { createProject } = useStore();
  const nav = useNavigate();
  const [topic, setTopic] = useState('');
  const [goal, setGoal] = useState<Goal>('thesis');
  const [from, setFrom] = useState(THIS_YEAR - 7);
  const [to, setTo] = useState(THIS_YEAR);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    const t = topic.trim();
    if (t.length < 6) {
      setError('Describe the area in a few words, for example “federated learning for clinical imaging”.');
      return;
    }
    if (from > to) {
      setError('The start year has to come before the end year.');
      return;
    }
    if (busy) return;
    setBusy(true);
    try {
      const id = await createProject(t, goal, [from, to]);
      nav(`/p/${id}/scope`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not reach the server. Try again.');
      setBusy(false);
    }
  }

  return (
    <form className="new" onSubmit={submit} noValidate>
      <div className="new-main">
        <span className="t-label">New map · manual setup</span>
        {/* The page's title is also the input's label: the h1 gives screen readers a heading
            to land on, the label keeps clicking the question focusing the input. */}
        <h1>
          <label htmlFor="topic" className="t-display new-q">
            Which research area should we chart?
          </label>
        </h1>
        <textarea
          id="topic"
          className="new-topic t-read"
          rows={2}
          placeholder="e.g. hallucination detection in large language models"
          value={topic}
          onChange={(e) => {
            setTopic(e.target.value);
            setError('');
          }}
          aria-describedby={error ? 'topic-error' : undefined}
          autoFocus
        />
        {error && (
          <p id="topic-error" className="new-error" role="alert">
            {error}
          </p>
        )}
        <div className="new-examples">
          <span className="t-label">Try</span>
          {EXAMPLES.map((ex) => (
            <button type="button" key={ex} className="chip" onClick={() => setTopic(ex)}>
              {ex}
            </button>
          ))}
        </div>

        <fieldset className="new-goal">
          <legend className="t-label">What is the map for?</legend>
          <div className="goal-options">
            {GOALS.map((g) => (
              <label key={g.id} className={`goal ${goal === g.id ? 'is-on' : ''}`}>
                <input type="radio" name="goal" value={g.id} checked={goal === g.id} onChange={() => setGoal(g.id)} />
                <strong>{g.label}</strong>
                <span>{g.hint}</span>
              </label>
            ))}
          </div>
        </fieldset>

        <fieldset className="new-years">
          <legend className="t-label">Publication years</legend>
          <div className="years">
            <label className="field">
              <span>From</span>
              <input className="input t-data" type="number" min={1950} max={THIS_YEAR} value={from} onChange={(e) => setFrom(Number(e.target.value))} />
            </label>
            <span className="years-dash" aria-hidden>
              –
            </span>
            <label className="field">
              <span>To</span>
              <input className="input t-data" type="number" min={1950} max={THIS_YEAR} value={to} onChange={(e) => setTo(Number(e.target.value))} />
            </label>
          </div>
        </fieldset>

        <div className="new-actions">
          <button type="submit" className="btn btn-primary btn-lg" disabled={busy}>
            {busy ? 'Proposing dimensions…' : 'Propose dimensions'} <Icon name="forward" />
          </button>
          <span className="new-note">Nothing is searched until you confirm the dimensions.</span>
          <Link to="/new" className="new-note" style={{ textDecoration: 'underline' }}>
            Use guided setup instead
          </Link>
        </div>
      </div>

      <aside className="new-aside" aria-label="What happens next">
        <span className="t-label">What happens next</span>
        <ol className="steps">
          <li>
            <strong>You confirm the dimensions.</strong>
            <span>We propose the ways research in the area differs, such as methods, settings and populations. You rename or add values.</span>
          </li>
          <li>
            <strong>We chart 500 to 1,000 papers.</strong>
            <span>Two independent searches, spread across years, each paper placed in its cell with the sentence that put it there.</span>
          </li>
          <li>
            <strong>Every gap is tested.</strong>
            <span>We search for papers that already fill each gap. Those that survive are marked as likely still open, uncertain or probably already studied.</span>
          </li>
        </ol>
      </aside>
    </form>
  );
}
