import { useCallback, useEffect, useState } from 'react';
import { matchPath, NavLink, Outlet, useLocation } from 'react-router-dom';
import { ASK_EVENT, READ_EVENT } from '../data/assistant';
import { useStore, visibleGaps } from '../data/store';
import { Assistant } from './Assistant';
import { Icon } from './Icon';
import './shell.css';

type Theme = 'light' | 'dark';

function initialTheme(): Theme {
  try {
    const saved = localStorage.getItem('researchlens.theme');
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    /* ignore */
  }
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

export function Mark({ size = 26 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden className="mark">
      <rect width="32" height="32" rx="3" fill="var(--ink)" />
      <rect x="6" y="6" width="8" height="8" fill="none" stroke="var(--paper)" strokeWidth="1.5" />
      <rect x="18" y="6" width="8" height="8" fill="var(--d3)" />
      <rect x="6" y="18" width="8" height="8" fill="var(--d4)" />
      <rect x="18.75" y="18.75" width="6.5" height="6.5" fill="none" stroke="var(--mark)" strokeWidth="1.6" />
    </svg>
  );
}

export function Shell() {
  const { projects, flags, project } = useStore();
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const loc = useLocation();
  const [navOpen, setNavOpen] = useState(false);
  const [askOpen, setAskOpen] = useState(false);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('researchlens.theme', theme);
    } catch {
      /* ignore */
    }
  }, [theme]);

  useEffect(() => {
    setNavOpen(false);
  }, [loc.pathname]);

  // Quick replies elsewhere on the page can ask the assistant something; open it for them.
  useEffect(() => {
    const open = () => setAskOpen(true);
    window.addEventListener(ASK_EVENT, open);
    window.addEventListener(READ_EVENT, open);
    return () => {
      window.removeEventListener(ASK_EVENT, open);
      window.removeEventListener(READ_EVENT, open);
    };
  }, []);

  const closeAsk = useCallback(() => setAskOpen(false), []);

  // What the assistant is looking at: a gap report, a map, or the maps overview.
  const gapMatch = matchPath('/p/:id/gaps/:gapId', loc.pathname);
  const mapMatch = matchPath('/p/:id/*', loc.pathname) ?? matchPath('/p/:id', loc.pathname);
  const ctxProject = project(gapMatch?.params.id ?? mapMatch?.params.id);
  const ctxGap = gapMatch ? ctxProject?.gaps.find((g) => g.id === gapMatch.params.gapId) : undefined;
  const assistantAvailable = !ctxProject || ctxProject.status === 'ready';

  const watchedCount = projects.flatMap((p) => p.gaps).filter((g) => flags.watched[g.id]).length;

  return (
    <div className={`shell ${askOpen && assistantAvailable ? 'has-assistant' : ''}`}>
      {/* Named so screen-reader users can tell it apart from the other side regions on a page. */}
      <aside className={`rail ${navOpen ? 'is-open' : ''}`} aria-label="Sidebar">
        <div className="rail-top">
          <NavLink to="/" className="brand" aria-label="ResearchLens home">
            <Mark />
            <span className="brand-name">ResearchLens</span>
          </NavLink>
          <button className="btn btn-ghost rail-toggle" onClick={() => setNavOpen((o) => !o)} aria-expanded={navOpen} aria-label="Menu">
            <Icon name={navOpen ? 'x' : 'menu'} />
          </button>
        </div>

        <nav className="rail-nav" aria-label="Main">
          <NavLink to="/" end className="rail-link">
            Your maps
          </NavLink>
          <NavLink to="/watchlist" className="rail-link">
            Watchlist
            {watchedCount > 0 && <span className="rail-count t-data">{watchedCount}</span>}
          </NavLink>
          <NavLink to="/new" className="rail-link">
            New map
          </NavLink>
        </nav>

        <div className="rail-section">
          <span className="t-label rail-section-head">Contents</span>
          <ol className="rail-projects">
            {projects.map((p) => {
              const open = visibleGaps(p, flags).filter((g) => g.verdict === 'open').length;
              const to = p.status === 'scoping' ? `/p/${p.id}/scope` : p.status === 'building' ? `/p/${p.id}/build` : `/p/${p.id}`;
              return (
                <li key={p.id}>
                  <NavLink to={to} className="rail-project">
                    <span className="rail-project-name">{p.topic}</span>
                    <span className="rail-project-meta">
                      {p.status === 'ready'
                        ? `${open} open gap${open === 1 ? '' : 's'}`
                        : p.status === 'scoping'
                          ? 'Draft'
                          : 'Being built'}
                    </span>
                  </NavLink>
                </li>
              );
            })}
          </ol>
        </div>

        <div className="rail-foot">
          <div className="rail-user">
            <span className="avatar" aria-hidden>
              K
            </span>
            <span>Your account</span>
          </div>
          <button
            className="btn btn-ghost"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
          >
            <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
          </button>
        </div>
      </aside>

      <main className="stage">
        <Outlet />
      </main>

      {assistantAvailable && (
        <>
          <button
            className={`as-launch ${askOpen ? 'is-hidden' : ''}`}
            onClick={() => setAskOpen(true)}
            aria-expanded={askOpen}
            tabIndex={askOpen ? -1 : 0}
          >
            <span className="as-launch-mark" aria-hidden>
              ?
            </span>
            {ctxGap ? 'Ask about this gap' : ctxProject ? 'Ask about this map' : 'Ask the assistant'}
          </button>
          <Assistant open={askOpen} onClose={closeAsk} project={ctxProject} gap={ctxGap} />
        </>
      )}
    </div>
  );
}
