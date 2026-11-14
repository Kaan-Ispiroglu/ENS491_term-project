// Store backed by the real API. Same interface as the demo store (storeCore.ts).

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { api, ApiError, type ProjectSummary, type ServerFlags } from '../api/client';
import { Ctx, type Flags, type ProjectState, type Store } from './storeCore';
import type { Dimension, Project } from './types';

const POLL_MS = 2000;
const EMPTY_FLAGS: Flags = { watched: {}, dismissed: {}, challenges: {}, restored: {} };

/** Fills what the API may leave out so pages can rely on the full shape. */
function normalize(p: Partial<Project> & Pick<Project, 'id'>): Project {
  return {
    topic: '',
    goal: 'thesis',
    window: [0, 0],
    status: 'scoping',
    dims: [],
    papers: [],
    gaps: [],
    implausible: [],
    createdOn: '',
    coverage: 0,
    events: [],
    seed: 0,
    demo: false,
    ...p,
    sinceLastVisit: Array.isArray(p.sinceLastVisit) ? p.sinceLastVisit : [],
  };
}

function stub(s: ProjectSummary): Project {
  return normalize({ ...s, paperCount: s.paperCount });
}

export function ApiStoreProvider({ children }: { children: ReactNode }) {
  const [order, setOrder] = useState<string[]>([]);
  const [items, setItems] = useState<Record<string, Project>>({});
  const [full, setFull] = useState<Record<string, true>>({});
  const [failed, setFailed] = useState<Record<string, 'error' | 'missing'>>({});
  const [listState, setListState] = useState<Store['listState']>('loading');
  const [flags, setFlags] = useState<Flags>(EMPTY_FLAGS);
  const [mapCommand, setMapCommand] = useState<Store['mapCommand']>(null);

  const fullRef = useRef(full);
  fullRef.current = full;
  const inflight = useRef(new Map<string, Promise<void>>());
  const flagsRef = useRef(flags);
  flagsRef.current = flags;
  const polls = useRef(new Map<string, number>());

  const put = useCallback((p: Project, isFull: boolean) => {
    setItems((m) => ({ ...m, [p.id]: p }));
    if (isFull) setFull((f) => ({ ...f, [p.id]: true }));
    setFailed((f) => {
      if (!f[p.id]) return f;
      const { [p.id]: _gone, ...rest } = f;
      return rest;
    });
    setOrder((o) => (o.includes(p.id) ? o : [p.id, ...o]));
  }, []);

  const loadProject = useCallback(
    (id: string, force = false) => {
      if (!force && fullRef.current[id]) return Promise.resolve();
      const running = inflight.current.get(id);
      if (running) return running;
      const job = api
        .getProject(id)
        .then((p) => put(normalize(p), true))
        .catch((e) => {
          if (fullRef.current[id]) return; // keep showing what we have
          setFailed((f) => ({ ...f, [id]: e instanceof ApiError && e.status === 404 ? 'missing' : 'error' }));
        })
        .finally(() => inflight.current.delete(id));
      inflight.current.set(id, job);
      return job;
    },
    [put],
  );

  const pollChallenge = useCallback((gapId: string) => {
    window.clearTimeout(polls.current.get(gapId));
    const tick = async () => {
      try {
        const c = await api.getChallenge(gapId);
        setFlags((f) => ({ ...f, challenges: { ...f.challenges, [gapId]: c } }));
        if (c.state === 'checking') polls.current.set(gapId, window.setTimeout(tick, POLL_MS));
        else polls.current.delete(gapId);
      } catch {
        polls.current.set(gapId, window.setTimeout(tick, POLL_MS * 2));
      }
    };
    polls.current.set(gapId, window.setTimeout(tick, POLL_MS));
  }, []);

  const applyFlags = useCallback(
    (sf: ServerFlags) => {
      setFlags((f) => ({ watched: sf.watched ?? {}, dismissed: sf.dismissed ?? {}, challenges: sf.challenges ?? {}, restored: f.restored }));
      for (const [gapId, c] of Object.entries(sf.challenges ?? {})) if (c.state === 'checking') pollChallenge(gapId);
    },
    [pollChallenge],
  );

  const reloadList = useCallback(() => {
    setListState('loading');
    api
      .listProjects()
      .then((list) => {
        setItems((m) => {
          const next = { ...m };
          for (const s of list) if (!fullRef.current[s.id] || !next[s.id]) next[s.id] = stub(s);
          return next;
        });
        setOrder(list.map((s) => s.id));
        setListState('ready');
        // Maps on the overview and the contents list need their papers and gaps.
        for (const s of list) void loadProject(s.id);
      })
      .catch(() => setListState('error'));
    api
      .flags()
      .then(applyFlags)
      .catch(() => {
        /* flags are cosmetic until a gap is opened; the next action retries */
      });
  }, [applyFlags, loadProject]);

  useEffect(() => {
    reloadList();
    const timers = polls.current;
    return () => {
      for (const t of timers.values()) window.clearTimeout(t);
    };
  }, [reloadList]);

  const projects = useMemo(() => order.map((id) => items[id]).filter(Boolean), [order, items]);

  const store: Store = {
    mode: 'api',
    listState,
    reloadList,
    projects,
    flags,
    mapCommand,
    sendMapCommand: (cmd) => setMapCommand((c) => ({ seq: (c?.seq ?? 0) + 1, cmd })),
    project: (id) => (id ? items[id] : undefined),
    projectState: (id): ProjectState => {
      if (!id) return 'missing';
      if (full[id]) return 'ready';
      return failed[id] ?? 'loading';
    },
    loadProject: async (id, force) => {
      if (force)
        setFailed((f) => {
          const { [id]: _gone, ...rest } = f;
          return rest;
        });
      await loadProject(id, force);
    },
    createProject: async (topic, goal, window) => {
      const p = normalize(await api.createProject(topic, goal, window));
      put(p, true);
      return p.id;
    },
    updateDims: async (id, dims: Dimension[]) => {
      put(normalize(await api.saveScope(id, dims)), true);
    },
    startBuild: async (id) => {
      await api.startBuild(id);
      setItems((m) => (m[id] ? { ...m, [id]: { ...m[id], status: 'building' } } : m));
    },
    splitValue: async (id, dimId, valueId, into) => {
      await api.split(id, dimId, valueId, into);
      setItems((m) => (m[id] ? { ...m, [id]: { ...m[id], status: 'building' } } : m));
    },
    finishBuild: () => {},
    visit: (id) => {
      api.visit(id).catch(() => {
        /* only clears a note; not worth interrupting the reader */
      });
    },
    toggleWatch: (gapId) => {
      const next = !flagsRef.current.watched[gapId];
      setFlags((f) => ({ ...f, watched: { ...f.watched, [gapId]: next } }));
      api.watch(gapId, next).catch(() => setFlags((f) => ({ ...f, watched: { ...f.watched, [gapId]: !next } })));
    },
    dismissGap: (gapId, reason) => {
      const before = flagsRef.current.dismissed[gapId];
      setFlags((f) => ({ ...f, dismissed: { ...f.dismissed, [gapId]: reason } }));
      api.dismiss(gapId, reason).catch(() =>
        setFlags((f) => {
          const dismissed = { ...f.dismissed };
          if (before === undefined) delete dismissed[gapId];
          else dismissed[gapId] = before;
          return { ...f, dismissed };
        }),
      );
    },
    restoreGap: (gapId) => {
      const before = flagsRef.current.dismissed[gapId];
      setFlags((f) => {
        const dismissed = { ...f.dismissed };
        delete dismissed[gapId];
        return { ...f, dismissed, restored: { ...f.restored, [gapId]: true } };
      });
      api.restore(gapId).catch(() => {
        setFlags((f) => {
          const restored = { ...f.restored };
          delete restored[gapId];
          return { ...f, restored, dismissed: before !== undefined ? { ...f.dismissed, [gapId]: before } : f.dismissed };
        });
      });
    },
    challengeGap: (gapId, doi) => {
      setFlags((f) => ({ ...f, challenges: { ...f.challenges, [gapId]: { doi, state: 'checking' } } }));
      api
        .challenge(gapId, doi)
        .then(() => pollChallenge(gapId))
        .catch((e: Error) =>
          setFlags((f) => ({ ...f, challenges: { ...f.challenges, [gapId]: { doi, state: 'done', outcome: e.message } } })),
        );
    },
  };

  return <Ctx.Provider value={store}>{children}</Ctx.Provider>;
}
