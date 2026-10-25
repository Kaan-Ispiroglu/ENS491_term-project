import type { ReactNode } from 'react';
import { NotFound } from '../pages/NotFound';
import type { ProjectState } from '../data/storeCore';

/** What to show while a project is loading, failed to load, or does not exist; null when it is ready. */
export function pendingView(state: ProjectState, retry: () => void, what = 'the map'): ReactNode {
  if (state === 'ready') return null;
  if (state === 'missing') return <NotFound />;
  return (
    <div style={{ maxWidth: 560, margin: '12vh auto', display: 'grid', gap: 14 }} role="status">
      <span className="t-label">{state === 'loading' ? 'One moment' : 'No connection'}</span>
      <h1 className="t-display" style={{ fontSize: 36 }}>
        {state === 'loading' ? `Loading ${what}…` : 'Could not reach the server. Try again.'}
      </h1>
      {state === 'error' && (
        <button className="btn btn-primary" style={{ justifySelf: 'start' }} onClick={retry}>
          Try again
        </button>
      )}
    </div>
  );
}
