import { Fragment, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { api, NETWORK_ERROR } from '../api/client';
import { answer, ASK_EVENT, READ_EVENT, SUGGESTIONS, type ReadingPaper, type Reply, type ReplyAction } from '../data/assistant';
import { answerText, type Answer, type Question } from '../data/conversation';
import { downloadFromUrl, downloadGapLocal } from '../data/exportGap';
import { useStore } from '../data/store';
import type { Gap, Project } from '../data/types';
import { Icon } from './Icon';
import { QuestionCard } from './QuestionCard';
import { QuickReplies } from './QuickReplies';
import './assistant.css';

type Message = { id: number; role: 'user' | 'assistant'; text: string; reply?: Reply; answered?: boolean };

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

/** Starter chips for an empty panel, by what is in view. */
function starters(project?: Project, gap?: Gap, reading?: ReadingPaper | null) {
  if (reading) return ['What are its main findings?', 'What limitations does it state?', 'How does it relate to this map?'];
  if (gap) return ['Why is it still open?', 'How could I narrow it?', 'Has anyone done this already?'];
  if (project) return ['Summarise this map', 'Which gap should I start with?', 'Compare two dimensions'];
  return SUGGESTIONS.home;
}

interface Props {
  open: boolean;
  onClose: () => void;
  project?: Project;
  gap?: Gap;
}

export function Assistant({ open, onClose, project, gap }: Props) {
  const { projects, sendMapCommand, mode, flags, toggleWatch } = useStore();
  const nav = useNavigate();
  const [done, setDone] = useState<Record<string, true>>({});
  const [readingAny, setReading] = useState<ReadingPaper | null>(null);
  // A paper is read only while its own map is in view.
  const reading = readingAny && project && readingAny.projectId === project.id ? readingAny : null;
  const key = reading ? `paper:${reading.projectId}:${reading.id}` : gap ? `gap:${gap.id}` : project ? `map:${project.id}` : 'home';
  const [threads, setThreads] = useState<Record<string, Message[]>>({});
  const [draft, setDraft] = useState('');
  const [thinking, setThinking] = useState(false);
  const listRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const messages = threads[key] ?? [];
  const askRef = useRef<(q: string) => void>(() => {});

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
        .ask({ question: q, projectId: project?.id, gapId: gap?.id, paperId: reading?.id, history })
        .then((r) => finish({ ...r, sources: r.sources ?? [], links: r.links ?? [] }))
        .catch((e) => finish({ text: e instanceof Error ? e.message : NETWORK_ERROR, sources: [], links: [] }));
      return;
    }
    window.setTimeout(() => finish(answer(q, { projects, project, gap })), 650);
  }

  askRef.current = ask;
  useEffect(() => {
    const onAsk = (e: Event) => askRef.current((e as CustomEvent<string>).detail);
    window.addEventListener(ASK_EVENT, onAsk);
    return () => window.removeEventListener(ASK_EVENT, onAsk);
  }, []);

  useEffect(() => {
    const onRead = (e: Event) => setReading((e as CustomEvent<ReadingPaper>).detail);
    window.addEventListener(READ_EVENT, onRead);
    return () => window.removeEventListener(READ_EVENT, onRead);
  }, []);

  function answerCard(m: Message, q: Question, a: Answer) {
    setThreads((t) => ({ ...t, [key]: (t[key] ?? []).map((x) => (x.id === m.id ? { ...x, answered: true } : x)) }));
    ask(answerText(q, a));
  }

  function runAction(a: ReplyAction, tag: string) {
    const find = (gapId: string) => {
      for (const pr of projects) {
        const gg = pr.gaps.find((x) => x.id === gapId);
        if (gg) return { pr, gg };
      }
    };
    if (a.type === 'command') {
      if (project) sendMapCommand(a.command);
      setDone((d) => ({ ...d, [tag]: true }));
    } else if (a.type === 'open') {
      nav(a.to);
    } else if (a.type === 'watch') {
      toggleWatch(a.gapId);
    } else {
      if (mode === 'api') void api.exportUrl(a.gapId, a.format).then(downloadFromUrl);
      else {
        const hit = find(a.gapId);
        if (hit) downloadGapLocal(hit.pr, hit.gg, a.format);
      }
      setDone((d) => ({ ...d, [tag]: true }));
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    ask(draft);
  }

  const about = reading ? reading.title : gap ? gap.title : project ? project.topic : 'Your maps';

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
              {reading
                ? 'Ask about this paper. Answers come from its open-access full text when there is one, otherwise from its abstract, with every passage cited. When the paper has no answer, I say so.'
                : `Ask about the papers and gaps ${project ? 'in this map' : 'in your maps'}. Answers come only from the map, with every paper cited. When the map has no answer, I say so.`}
            </p>
            <span className="t-label">Try asking</span>
            <QuickReplies items={starters(project, gap, reading).map((x) => ({ label: x, onClick: () => ask(x) }))} compact />
          </div>
        )}

        {messages.map((m, mi) =>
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
              {m.reply?.ask && !m.answered && (
                <QuestionCard compact question={m.reply.ask} submitLabel="Answer" busy={thinking} onSubmit={(a) => answerCard(m, m.reply!.ask!, a)} />
              )}
              {m.reply?.actions && m.reply.actions.length > 0 && (
                <QuickReplies
                  compact
                  items={m.reply.actions.map((a, i) => {
                    const tag = `${m.id}:${i}`;
                    const watching = a.type === 'watch' && flags.watched[a.gapId];
                    return {
                      label: a.type === 'watch' ? (watching ? 'Watching' : a.label) : done[tag] ? `${a.label} (done)` : a.label,
                      pressed: a.type === 'watch' ? !!watching : undefined,
                      icon: a.type === 'watch' ? <Icon name="eye" size={13} /> : a.type === 'export' ? <Icon name="download" size={13} /> : a.type === 'open' ? <Icon name="forward" size={13} /> : undefined,
                      onClick: () => runAction(a, tag),
                    };
                  })}
                />
              )}
              {m.reply && m.reply.sources.length > 0 && (
                <ol className="msg-sources">
                  {m.reply.sources.map((s, i) => (
                    <li key={i}>{s.label}</li>
                  ))}
                </ol>
              )}
              {mi === messages.length - 1 && !thinking && m.reply?.suggestions && m.reply.suggestions.length > 0 && !(m.reply.ask && !m.answered) && (
                <QuickReplies compact label="You could ask" items={m.reply.suggestions.map((x) => ({ label: x, onClick: () => ask(x) }))} />
              )}
            </article>
          ),
        )}

        {thinking && (
          <p className="msg-thinking" role="status">
            {reading ? 'Reading the paper' : 'Reading the map'}<span className="dots" aria-hidden />
          </p>
        )}
      </div>

      {reading && (
        <div className="as-reading">
          <p className="as-reading-text">
            <span className="t-label">Reading</span> {reading.title}
          </p>
          <button type="button" className="btn btn-ghost" onClick={() => setReading(null)} aria-label={`Stop reading ${reading.title}`}>
            Stop reading
          </button>
        </div>
      )}

      <form className="as-input" onSubmit={submit}>
        <textarea
          ref={inputRef}
          rows={2}
          value={draft}
          placeholder={reading ? 'Ask about this paper' : gap ? 'Ask about this gap' : project ? 'Ask about this map' : 'Ask about your maps'}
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
