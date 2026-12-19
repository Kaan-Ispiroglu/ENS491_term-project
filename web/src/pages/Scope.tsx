import { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { Icon } from '../components/Icon';
import { slug, valueKind } from '../data/generate';
import { pendingView } from '../components/Pending';
import { useStore } from '../data/store';
import { useProject } from '../data/useProject';
import type { Dimension, ValueKind } from '../data/types';
import { NotFound } from './NotFound';
import './scope.css';

function uid(base: string, taken: string[]) {
  let id = slug(base);
  let i = 2;
  while (taken.includes(id)) id = `${slug(base)}-${i++}`;
  return id;
}

export function Scope() {
  const { id } = useParams();
  const { updateDims, startBuild } = useStore();
  const { p, state, retry } = useProject(id);
  const nav = useNavigate();
  const [dims, setDims] = useState<Dimension[]>(() => (p ? structuredClone(p.dims) : []));
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState('');

  useEffect(() => {
    if (p) setDims(structuredClone(p.dims));
    // Only reset when switching projects, not on every store update.
  }, [p?.id]);

  // The fixed "Ask about this map" button would sit on top of the bar's "Build the map" button.
  // Publish the bar's height so the button can rise above it (see .as-launch in scope.css);
  // the bar wraps onto more lines on narrow screens, so its height is measured, not assumed.
  const [bar, setBar] = useState<HTMLElement | null>(null);
  useEffect(() => {
    if (!bar) return;
    const root = document.documentElement;
    const publish = () => root.style.setProperty('--scope-bar-h', `${bar.offsetHeight}px`);
    publish();
    const ro = new ResizeObserver(publish);
    ro.observe(bar);
    return () => {
      ro.disconnect();
      root.style.removeProperty('--scope-bar-h');
    };
  }, [bar]);

  const pending = pendingView(state, retry, 'the dimensions');
  if (pending) return pending;
  if (!p) return <NotFound />;

  const edit = (i: number, fn: (d: Dimension) => Dimension) => setDims((ds) => ds.map((d, j) => (j === i ? fn(structuredClone(d)) : d)));

  const combos = dims.reduce((n, d) => n * Math.max(1, d.values.length), 1);
  const axisCells = (dims[0]?.values.length ?? 0) * (dims[1]?.values.length ?? 0);
  const problems = [
    dims.length < 2 && 'A map needs at least two dimensions.',
    dims.some((d) => d.values.length < 2) && 'Every dimension needs at least two values.',
    dims.some((d) => !d.name.trim()) && 'Every dimension needs a name.',
  ].filter(Boolean) as string[];

  function addValue(i: number) {
    const text = (drafts[dims[i].id] ?? '').trim();
    if (!text) return;
    edit(i, (d) => {
      d.values.push({ id: uid(text, d.values.map((v) => v.id)), label: text });
      return d;
    });
    setDrafts((s) => ({ ...s, [dims[i].id]: '' }));
  }

  async function build() {
    if (!p || problems.length || busy) return;
    setBusy(true);
    setFailure('');
    try {
      await updateDims(p.id, dims);
      await startBuild(p.id);
      nav(`/p/${p.id}/build`);
    } catch (e) {
      setFailure(e instanceof Error ? e.message : 'Could not reach the server. Try again.');
      setBusy(false);
    }
  }

  return (
    <div className="scope">
      <header className="scope-head">
        <Link to="/" className="btn btn-ghost back">
          <Icon name="back" /> Maps
        </Link>
        <span className="t-label">Step 1 of 3 · Confirm the dimensions</span>
        <h1 className="t-display scope-title">{p.topic}</h1>
        <p className="scope-lede">
          These are the ways the research in this area differs: its methods, settings, populations. Every paper will be placed on each
          of them, and a gap is a combination nobody has studied. Rename, remove or add values until they match how you think about the
          field.
        </p>
      </header>

      <div className="dims">
        {dims.map((d, i) => (
          <section key={d.id} className={`dim ${i < 2 ? 'dim-axis' : ''}`} aria-label={`Dimension: ${d.name || 'unnamed'}`}>
            <div className="dim-head">
              <span className="dim-badge t-label">{i === 0 ? 'Columns of the map' : i === 1 ? 'Rows of the map' : 'Additional dimension'}</span>
              <button
                className="btn btn-ghost dim-remove"
                aria-label={`Remove dimension ${d.name}`}
                onClick={() => setDims((ds) => ds.filter((_, j) => j !== i))}
              >
                <Icon name="trash" size={15} />
              </button>
            </div>
            <input
              className="dim-name t-display"
              value={d.name}
              aria-label="Dimension name"
              onChange={(e) => edit(i, (x) => ({ ...x, name: e.target.value }))}
            />
            <ul className="values">
              {d.values.map((v, k) => (
                <li key={v.id} className="value">
                  <input
                    className="value-input"
                    value={v.label}
                    aria-label={`Value ${k + 1} of ${d.name}`}
                    onChange={(e) =>
                      edit(i, (x) => {
                        x.values[k].label = e.target.value;
                        return x;
                      })
                    }
                  />
                  <select
                    className="value-kind"
                    value={valueKind(v)}
                    aria-label={`What kind of value ${v.label || k + 1} is`}
                    title="Only values that are a choice are used to look for unstudied combinations"
                    onChange={(e) =>
                      edit(i, (x) => {
                        x.values[k].kind = e.target.value as ValueKind;
                        return x;
                      })
                    }
                  >
                    <option value="choice">A choice</option>
                    <option value="catchall">Groups several cases</option>
                    <option value="absence">Describes something missing</option>
                  </select>
                  <button
                    className="value-remove"
                    aria-label={`Remove ${v.label}`}
                    onClick={() =>
                      edit(i, (x) => {
                        x.values.splice(k, 1);
                        return x;
                      })
                    }
                  >
                    <Icon name="x" size={13} />
                  </button>
                </li>
              ))}
            </ul>
            <form
              className="value-add"
              onSubmit={(e) => {
                e.preventDefault();
                addValue(i);
              }}
            >
              <input
                className="input"
                placeholder="Add a value"
                value={drafts[d.id] ?? ''}
                onChange={(e) => setDrafts((s) => ({ ...s, [d.id]: e.target.value }))}
                aria-label={`Add a value to ${d.name}`}
              />
              <button className="btn" type="submit" aria-label="Add value">
                <Icon name="plus" />
              </button>
            </form>
          </section>
        ))}
        <button
          className="dim dim-new"
          onClick={() =>
            setDims((ds) => [...ds, { id: uid('dimension', ds.map((d) => d.id)), name: 'New dimension', values: [] }])
          }
        >
          <Icon name="plus" size={20} />
          <span>Add a dimension</span>
        </button>
      </div>

      <footer className="scope-bar" ref={setBar}>
        <div className="scope-bar-info">
          <span>{dims.length} dimensions</span>
          <span>{axisCells} cells on the map</span>
          <span>{combos.toLocaleString()} combinations in total</span>
        </div>
        {failure ? (
          <p className="scope-problem" role="alert">
            {failure}
          </p>
        ) : problems.length > 0 ? (
          <p className="scope-problem" role="status">
            {problems[0]}
          </p>
        ) : (
          <p className="scope-ok">The first two dimensions become the map’s columns and rows. You can switch axes later.</p>
        )}
        <button className="btn btn-mark btn-lg" onClick={build} disabled={problems.length > 0 || busy}>
          Build the map <Icon name="forward" />
        </button>
      </footer>
    </div>
  );
}
