import { Fragment, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { api, NETWORK_ERROR } from '../api/client';
import { answer, SUGGESTIONS, type Reply } from '../data/assistant';
import { useStore } from '../data/store';
import type { Gap, Project } from '../data/types';
import { Icon } from './Icon';
import './assistant.css';

type Message = { id: number; role: 'user' | 'assistant'; text: string; reply?: Reply };

/** Renders the reply markup: paragraphs, "- " lists, **bold** and [n] citations. */
function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|\[\d+\])/g).map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) return <strong key={i}>{part.slice(2, -2)}</strong>;
    const m = part.match(/^\[(\d+)\]$/);
    if (m) return <sup key={i} className="cite-mark">{m[1]}</sup>;
    return <Fragment key={i}>{part}</Fragment>;
  });
}

function Prose({ text }: { text: string }) {
  return (
    <>
      {text.split('\n\n').map((block, i) => {
        const lines = block.split('\n');
        if (lines.every((l) => l.startsWith('- ')))
          return (
            <ul key={i}>
              {lines.map((l, j) => (
                <li key={j}>{inline(l.slice(2))}</li>
              ))}
            </ul>
          );
        return <p key={i}>{inline(block)}</p>;
      })}
    </>
  );
}

interface Props {
  open: boolean;
  onClose: () => void;
  project?: Project;
  gap?: Gap;
}

export function Assistant({ open, onClose, project, gap }: Props) {
  const { projects, sendMapCommand, mode } = useStore();
  const key = gap ? `gap:${gap.id}` : project ? `map:${project.id}` : 'home';
  const [threads, setThreads] = useState<Record<string, Message[]>>({});
  const [draft, setDraft] = useState('');
  const [thinking, setThinking] = useState(false);
  const listRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const messages = threads[key] ?? [];
  const suggestions = gap ? SUGGESTIONS.gap : project ? SUGGESTIONS.map : SUGGESTIONS.home;

  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open, key]);

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages.length, thinking]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  function ask(text: string) {
    const q = text.trim();
    if (!q || thinking) return;
    const id = Date.now();
    setThreads((t) => ({ ...t, [key]: [...(t[key] ?? []), { id, role: 'user', text: q }] }));
    setDraft('');
    setThinking(true);
    const finish = (reply: Reply) => {
      if (reply.command && project) sendMapCommand(reply.command);
      setThreads((t) => ({ ...t, [key]: [...(t[key] ?? []), { id: id + 1, role: 'assistant', text: reply.text, reply }] }));
      setThinking(false);
    };
    if (mode === 'api') {
      const history = messages.map((m) => ({ role: m.role, text: m.text }));
      api
        .ask({ question: q, projectId: project?.id, gapId: gap?.id, history })
        .then((r) => finish({ ...r, sources: r.sources ?? [], links: r.links ?? [] }))
        .catch((e) => finish({ text: e instanceof Error ? e.message : NETWORK_ERROR, sources: [], links: [] }));
      return;
    }
    window.setTimeout(() => finish(answer(q, { projects, project, gap })), 650);
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    ask(draft);
  }

  const about = gap ? gap.title : project ? project.topic : 'Your maps';

  return (
    <aside className={`assistant ${open ? 'is-open' : ''}`} aria-label="Research assistant" aria-hidden={!open}>
      <header className="as-head">
        <div>
          <h2 className="as-title t-display">Research assistant</h2>
          <p className="as-about">
            <span className="t-label">About</span> {about}
          </p>
        </div>
        <button className="btn btn-ghost" onClick={onClose} aria-label="Close the assistant">
          <Icon name="x" />
        </button>
      </header>

      <div className="as-body" ref={listRef}>
        {messages.length === 0 && (
          <div className="as-intro">
            <p>
              Ask about the papers and gaps {project ? 'in this map' : 'in your maps'}. Answers come only from the map, with every
              paper cited. When the map has no answer, I say so.
            </p>
            <span className="t-label">Try asking</span>
            <ul className="as-suggest">
              {suggestions.map((s) => (
                <li key={s}>
                  <button onClick={() => ask(s)}>{s}</button>
                </li>
              ))}
            </ul>
          </div>
        )}

        {messages.map((m) =>
          m.role === 'user' ? (
            <p key={m.id} className="msg-user">
              {m.text}
            </p>
          ) : (
            <article key={m.id} className="msg-assistant">
              <div className="msg-prose t-read">
                <Prose text={m.text} />
              </div>
              {m.reply?.applied && (
                <p className="msg-applied">
                  <Icon name="check" size={14} /> {m.reply.applied}
                </p>
              )}
              {m.reply && m.reply.links.length > 0 && (
                <div className="msg-links">
                  {m.reply.links.map((l) => (
                    <Link key={l.to} to={l.to} className="msg-link">
                      {l.label} <Icon name="forward" size={14} />
                    </Link>
                  ))}
                </div>
              )}
              {m.reply && m.reply.sources.length > 0 && (
                <ol className="msg-sources">
                  {m.reply.sources.map((s, i) => (
                    <li key={i}>{s.label}</li>
                  ))}
                </ol>
              )}
            </article>
          ),
        )}

        {thinking && (
          <p className="msg-thinking" role="status">
            Reading the map<span className="dots" aria-hidden />
          </p>
        )}
      </div>

      <form className="as-input" onSubmit={submit}>
        <textarea
          ref={inputRef}
          rows={2}
          value={draft}
          placeholder={gap ? 'Ask about this gap' : project ? 'Ask about this map' : 'Ask about your maps'}
          aria-label="Your question"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              ask(draft);
            }
          }}
        />
        <div className="as-input-row">
          <span className="as-note">{mode === 'api' ? 'Answers use only the data of the map in view.' : 'Demo answers, computed from the map’s data.'}</span>
          <button className="btn btn-primary" type="submit" disabled={!draft.trim() || thinking}>
            Ask
          </button>
        </div>
      </form>
    </aside>
  );
}
