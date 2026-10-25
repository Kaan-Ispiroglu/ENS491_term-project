import { Link } from 'react-router-dom';

export function NotFound() {
  return (
    <div style={{ maxWidth: 560, margin: '12vh auto', display: 'grid', gap: 14 }}>
      <span className="t-label">Off the chart</span>
      <h1 className="t-display" style={{ fontSize: 48 }}>
        This page isn’t on any map.
      </h1>
      <p style={{ color: 'var(--ink-2)' }}>The link may point to a map or gap that was deleted, or it was mistyped.</p>
      <Link to="/" className="btn btn-primary" style={{ justifySelf: 'start' }}>
        Back to your maps
      </Link>
    </div>
  );
}
