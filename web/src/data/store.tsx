import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { DEMO } from '../config';
import { ApiStoreProvider } from './apiStore';
import { detectEmptyCells, generatePapers, slug } from './generate';
import { proposeDimensions, seedProjects } from './seed';
import { Ctx, type Flags, type Store } from './storeCore';
import type { Dimension, Goal, Project } from './types';

export { isSetAside, useStore, visibleGaps } from './storeCore';

interface StoredProject {
  id: string;
  topic: string;
  goal: Goal;
  window: [number, number];
  dims: Dimension[];
  seed: number;
  status: Project['status'];
  createdOn: string;
  builtOn?: string;
}

const KEY = 'researchlens.demo.v1';
const today = () => new Date().toISOString().slice(0, 10);

function load(): { flags: Flags; user: StoredProject[] } {
  const empty = { flags: { watched: { h1: true, h2: true, h7: true }, dismissed: {}, challenges: {}, restored: {} }, user: [] };
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return empty;
    const parsed = JSON.parse(raw);
    return { flags: { ...empty.flags, ...parsed.flags, challenges: {} }, user: parsed.user ?? [] };
  } catch {
    return empty;
  }
}

/** The papers a build produces. The build screen replays these one by one. */
export function materialize(dims: Dimension[], seed: number, window: [number, number]) {
  return generatePapers({ dims, holes: holesFor(dims, seed), n: 260 + (seed % 180), years: window, seed });
}

function hydrate(s: StoredProject): Project {
  const papers = s.status === 'ready' ? materialize(s.dims, s.seed, s.window) : [];
  const project: Project = {
    ...s,
    papers,
    gaps: [],
    implausible: [],
    coverage: 0.8 + (s.seed % 10) / 100,
    sinceLastVisit: [],
    events: [],
    demo: true,
  };
  if (s.status === 'ready') project.gaps = detectEmptyCells(papers, s.dims, [], s.seed);
  return project;
}

/** Leave a few combinations of the first two dimensions empty so a demo map has holes. */
function holesFor(dims: Dimension[], seed: number) {
  const [a, b] = dims;
  if (!a || !b || a.values.length < 2 || b.values.length < 2) return [];
  const holes = [];
  for (let i = 0; i < 3; i++) {
    const x = a.values[(seed + i * 3) % a.values.length];
    const y = b.values[(seed * 7 + i * 2) % b.values.length];
    holes.push({ [a.id]: x.id, [b.id]: y.id });
  }
  return holes;
}

/** Demo data in the browser, or the real API, depending on VITE_DEMO. */
export function StoreProvider({ children }: { children: ReactNode }) {
  return DEMO ? <DemoStoreProvider>{children}</DemoStoreProvider> : <ApiStoreProvider>{children}</ApiStoreProvider>;
}

function DemoStoreProvider({ children }: { children: ReactNode }) {
  const initial = useMemo(load, []);
  const [flags, setFlags] = useState<Flags>(initial.flags);
  const [user, setUser] = useState<StoredProject[]>(initial.user);
  const seeded = useMemo(seedProjects, []);
  const [seedOverrides, setSeedOverrides] = useState<Record<string, Partial<Project>>>({});
  const [mapCommand, setMapCommand] = useState<Store['mapCommand']>(null);

  useEffect(() => {
    try {
      localStorage.setItem(KEY, JSON.stringify({ flags: { watched: flags.watched, dismissed: flags.dismissed, restored: flags.restored }, user }));
    } catch {
      /* storage unavailable: state lives for this session only */
    }
  }, [flags, user]);

  const userProjects = useMemo(() => user.map(hydrate), [user]);

  const projects = useMemo(() => {
    const fromSeed = seeded.map((p) => {
      const o = seedOverrides[p.id];
      if (!o) return p;
      const merged = { ...p, ...o } as Project;
      if (o.status === 'ready' && p.status !== 'ready') {
        merged.papers = materialize(merged.dims, merged.seed, merged.window);
        merged.gaps = detectEmptyCells(merged.papers, merged.dims, [], merged.seed);
        merged.coverage = 0.83;
      }
      return merged;
    });
    return [...[...userProjects].reverse(), ...fromSeed];
  }, [seeded, seedOverrides, userProjects]);

  const project = useCallback((id: string | undefined) => projects.find((p) => p.id === id), [projects]);

  const patch = useCallback(
    (id: string, change: Partial<StoredProject>) => {
      if (seeded.some((p) => p.id === id)) {
        setSeedOverrides((o) => ({ ...o, [id]: { ...o[id], ...change } }));
      } else {
        setUser((u) => u.map((p) => (p.id === id ? { ...p, ...change } : p)));
      }
    },
    [seeded],
  );

  const store: Store = {
    mode: 'demo',
    listState: 'ready',
    reloadList: () => {},
    projectState: (id) => (projects.some((p) => p.id === id) ? 'ready' : 'missing'),
    loadProject: async () => {},
    visit: () => {},
    projects,
    flags,
    mapCommand,
    sendMapCommand: (cmd) => setMapCommand((c) => ({ seq: (c?.seq ?? 0) + 1, cmd })),
    project,
    createProject: (topic, goal, window) => {
      const base = slug(topic) || 'map';
      const id = `${base}-${Math.random().toString(36).slice(2, 6)}`;
      const seed = Math.floor(Math.random() * 1e6);
      setUser((u) => [
        ...u,
        { id, topic, goal, window, dims: proposeDimensions(topic), seed, status: 'scoping', createdOn: today() },
      ]);
      return Promise.resolve(id);
    },
    updateDims: async (id, dims) => patch(id, { dims }),
    startBuild: async (id) => patch(id, { status: 'building' }),
    splitValue: () => Promise.reject(new Error('Splitting a value needs the real backend.')),
    finishBuild: (id) => patch(id, { status: 'ready', builtOn: today() }),
    toggleWatch: (gapId) => setFlags((f) => ({ ...f, watched: { ...f.watched, [gapId]: !f.watched[gapId] } })),
    dismissGap: (gapId, reason) => setFlags((f) => ({ ...f, dismissed: { ...f.dismissed, [gapId]: reason } })),
    restoreGap: (gapId) =>
      setFlags((f) => {
        const dismissed = { ...f.dismissed };
        delete dismissed[gapId];
        return { ...f, dismissed, restored: { ...f.restored, [gapId]: true } };
      }),
    challengeGap: (gapId, doi) => {
      setFlags((f) => ({ ...f, challenges: { ...f.challenges, [gapId]: { doi, state: 'checking' } } }));
      window.setTimeout(() => {
        setFlags((f) => ({
          ...f,
          challenges: {
            ...f.challenges,
            [gapId]: {
              doi,
              state: 'done',
              outcome:
                'We read the paper you named. Its extracted facets match one dimension of this gap but not both, so the verdict stays.',
            },
          },
        }));
      }, 2600);
    },
  };

  return <Ctx.Provider value={store}>{children}</Ctx.Provider>;
}
