import { useEffect, useId, useRef, useState, type KeyboardEvent } from 'react';
import type { Answer, Question } from '../data/conversation';
import './question.css';

interface Props {
  question: Question;
  /** A previous answer to show (editing an earlier question). */
  initial?: Answer;
  onSubmit: (answer: Answer) => void;
  busy?: boolean;
  /** Smaller layout for the assistant panel. */
  compact?: boolean;
  submitLabel?: string;
  /** e.g. "2 of 5", shown above the prompt. */
  step?: string;
  autoFocus?: boolean;
}

/**
 * A question answered by clicking: options toggle on and off, "Something else…"
 * opens a text field, number keys pick options and Enter continues.
 */
export function QuestionCard({ question: q, initial, onSubmit, busy, compact, submitLabel = 'Continue', step, autoFocus }: Props) {
  const [selected, setSelected] = useState<string[]>(initial?.selected ?? q.preselected ?? []);
  const [otherOn, setOtherOn] = useState(Boolean(initial?.other));
  const [other, setOther] = useState(initial?.other ?? '');
  const root = useRef<HTMLDivElement>(null);
  const otherInput = useRef<HTMLInputElement>(null);
  const titleId = useId();

  useEffect(() => {
    setSelected(initial?.selected ?? q.preselected ?? []);
    setOtherOn(Boolean(initial?.other));
    setOther(initial?.other ?? '');
  }, [q.id]);

  useEffect(() => {
    if (autoFocus) root.current?.focus({ preventScroll: true });
  }, [q.id, autoFocus]);

  useEffect(() => {
    if (otherOn) otherInput.current?.focus();
  }, [otherOn]);

  const single = q.kind === 'single';
  const hasOther = otherOn && other.trim().length > 0;
  const ready = !busy && (selected.length > 0 || hasOther);

  function toggle(id: string) {
    if (busy) return;
    if (single) {
      setSelected((s) => (s[0] === id ? [] : [id]));
      setOtherOn(false);
    } else {
      setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));
    }
  }

  function toggleOther() {
    if (busy) return;
    setOtherOn((on) => {
      if (!on && single) setSelected([]);
      return !on;
    });
  }

  function submit() {
    if (!ready) return;
    onSubmit({ selected, other: hasOther ? other.trim() : undefined });
  }

  function onKey(e: KeyboardEvent<HTMLDivElement>) {
    if (e.target instanceof HTMLInputElement) {
      if (e.key === 'Enter') {
        e.preventDefault();
        submit();
      }
      return;
    }
    const n = Number(e.key);
    if (Number.isInteger(n) && n >= 1 && n <= q.options.length) {
      e.preventDefault();
      toggle(q.options[n - 1].id);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      submit();
    }
  }

  const maxYear = q.chart ? Math.max(1, ...Object.values(q.chart.counts)) : 1;

  return (
    <div
      ref={root}
      className={`qcard${compact ? ' qcard-compact' : ''}`}
      role="group"
      aria-labelledby={titleId}
      tabIndex={-1}
      onKeyDown={onKey}
    >
      {step && <span className="t-label qcard-step">{step}</span>}
      <p id={titleId} className="qcard-prompt">
        {q.prompt}
      </p>
      {q.why && <p className="qcard-why">{q.why}</p>}

      {q.chart && (
        <div className="qcard-chart" role="img" aria-label="Papers per year in the sample">
          {Object.entries(q.chart.counts)
            .sort(([a], [b]) => Number(a) - Number(b))
            .map(([year, n]) => (
              <span key={year} className="qcard-bar" title={`${year}: ${n}`}>
                <span style={{ height: `${(n / maxYear) * 100}%` }} />
                <small className="t-data">{year.slice(2)}</small>
              </span>
            ))}
        </div>
      )}

      <ul className="qcard-options" role={single ? 'radiogroup' : undefined}>
        {q.options.map((o, i) => {
          const on = selected.includes(o.id);
          return (
            <li key={o.id}>
              <button
                type="button"
                className={`qopt${on ? ' is-on' : ''}`}
                role={single ? 'radio' : 'checkbox'}
                aria-checked={on}
                disabled={busy}
                onClick={() => toggle(o.id)}
              >
                <span className={`qopt-box${single ? ' is-round' : ''}`} aria-hidden="true" />
                <span className="qopt-text">
                  <span className="qopt-label">{o.label}</span>
                  {o.detail && <span className="qopt-detail">{o.detail}</span>}
                </span>
                {o.evidence && <span className="qopt-evidence t-data">{o.evidence}</span>}
                {!compact && i < 9 && (
                  <kbd className="qopt-key" aria-hidden="true">
                    {i + 1}
                  </kbd>
                )}
              </button>
            </li>
          );
        })}
        {q.allowOther && (
          <li>
            <button
              type="button"
              className={`qopt qopt-other${otherOn ? ' is-on' : ''}`}
              role={single ? 'radio' : 'checkbox'}
              aria-checked={otherOn}
              disabled={busy}
              onClick={toggleOther}
            >
              <span className={`qopt-box${single ? ' is-round' : ''}`} aria-hidden="true" />
              <span className="qopt-text">
                <span className="qopt-label">Something else…</span>
              </span>
            </button>
            {otherOn && (
              <input
                ref={otherInput}
                className="input qopt-input"
                value={other}
                onChange={(e) => setOther(e.target.value)}
                placeholder="Type your answer"
                aria-label="Your own answer"
                disabled={busy}
              />
            )}
          </li>
        )}
      </ul>

      <div className="qcard-actions">
        {q.allowSkip && (
          <button type="button" className="btn btn-ghost" disabled={busy} onClick={() => onSubmit({ selected: [], skipped: true })}>
            Skip
          </button>
        )}
        <button type="button" className="btn btn-primary" disabled={!ready} onClick={submit}>
          {busy ? 'Working…' : submitLabel}
        </button>
      </div>
    </div>
  );
}
