import { Link } from 'react-router-dom';
import { Icon } from '../components/Icon';
import { KindGlyph, Probability, VerdictStamp } from '../components/Marks';
import { gapProbability } from '../data/generate';
import { useStore } from '../data/store';
import './watchlist.css';

export function Watchlist() {
  const { projects, flags, toggleWatch } = useStore();
  const rows = projects.flatMap((p) =>
    p.gaps
      .filter((g) => flags.watched[g.id])
      .map((g) => ({ p, g, last: p.events.filter((e) => e.gapId === g.id).sort((a, b) => b.date.localeCompare(a.date))[0] })),
  );
  rows.sort((a, b) => (b.last?.date ?? '').localeCompare(a.last?.date ?? ''));

  return (
    <div className="watch">
      <header className="watch-head">
        <span className="t-label">Watchlist</span>
        <h1 className="t-display watch-title">Gaps you are watching</h1>
        <p className="watch-sub">
          Every night new papers are mapped and checked against these gaps. When one is filled, it is marked closed here and you get
          an alert.
        </p>
      </header>

      {rows.length === 0 ? (
        <div className="watch-empty">
          <p>You are not watching any gaps yet. Open a gap on any map and choose Watch to follow it here.</p>
          <Link to="/" className="btn btn-primary">
            Go to your maps
          </Link>
        </div>
      ) : (
        <ol className="watch-list">
          {rows.map(({ p, g, last }) => (
            <li key={g.id} className={`watch-row ${g.verdict === 'closed' ? 'is-closed' : ''}`}>
              <KindGlyph kind={g.kind} size={20} />
              <div className="watch-main">
                <Link to={`/p/${p.id}/gaps/${g.id}`} className="watch-gap">
                  {g.title}
                </Link>
                <span className="watch-project">{p.topic}</span>
                {last ? (
                  <span className={`watch-event ev-${last.kind}`}>
                    <span className="t-data">{last.date}</span> {last.text}
                  </span>
                ) : (
                  <span className="watch-event">No changes since it was first detected.</span>
                )}
              </div>
              <div className="watch-right">
                <VerdictStamp verdict={g.verdict} size="sm" />
                <Probability value={gapProbability(g)} compact />
                <button className="btn btn-ghost watch-stop" onClick={() => toggleWatch(g.id)} aria-label={`Stop watching ${g.title}`}>
                  <Icon name="x" size={14} /> Stop watching
                </button>
              </div>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
