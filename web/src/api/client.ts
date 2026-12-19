// Typed client for the ResearchLens API (docs/API.md). Field names match src/data/types.ts.

import type { Reply } from '../data/assistant';
import type { Answer, Conversation, Question } from '../data/conversation';
import type { Dimension, Gap, Paper, Project, ProjectStatus, WatchEvent, Goal } from '../data/types';

const BASE: string = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') ?? '';

export const NETWORK_ERROR = 'Could not reach the server. Try again.';

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

type TokenGetter = () => string | null | undefined | Promise<string | null | undefined>;
let tokenGetter: TokenGetter | null = null;

/** The auth provider registers how to read the current bearer token. */
export function setTokenGetter(fn: TokenGetter | null) {
  tokenGetter = fn;
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { Accept: 'application/json' };
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  const token = tokenGetter ? await tokenGetter() : null;
  if (token) headers.Authorization = `Bearer ${token}`;

  let res: Response;
  try {
    res = await fetch(BASE + path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  } catch {
    throw new ApiError(0, NETWORK_ERROR);
  }
  if (!res.ok) {
    let detail: string | undefined;
    try {
      const j = await res.json();
      if (typeof j?.detail === 'string') detail = j.detail;
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail ?? `The server could not do that (error ${res.status}). Try again.`);
  }
  try {
    return (await res.json()) as T;
  } catch {
    throw new ApiError(res.status, 'The server sent an unreadable answer. Try again.');
  }
}

const get = <T>(p: string) => request<T>('GET', p);
const post = <T>(p: string, b?: unknown) => request<T>('POST', p, b ?? {});
const enc = encodeURIComponent;

// ---------------------------------------------------------------- shapes

export interface ProjectSummary {
  id: string;
  topic: string;
  goal: Goal;
  window: [number, number];
  status: ProjectStatus;
  dims: Dimension[];
  createdOn: string;
  builtOn?: string;
  coverage: number;
  coverageEstimated?: boolean;
  paperCount: number;
  gapCount: number;
  openGapCount: number;
  sinceLastVisit: string[];
  demo: boolean;
}

export interface BuildJob {
  buildId: string;
  state: string;
  stages: Array<{ name: string; state: string }>;
  counters: { found?: number; mapped?: number; gaps?: number; checked?: number };
  error?: string;
}

export type UiStage = 'harvest' | 'map' | 'detect' | 'tribunal' | 'argue';

export interface BuildEventMap {
  stage: { stage: string; uiStage: UiStage; state: 'running' | 'done' };
  counters: { found?: number; mapped?: number; gaps?: number; checked?: number };
  years: { counts: Record<string, number> };
  cells: { x: string; y: string; counts: Record<string, number> };
  log: { text: string };
  done: { projectId: string };
  error: { message: string };
}

export interface ChallengeState {
  doi: string;
  state: 'checking' | 'done';
  outcome?: string;
}

export interface ServerFlags {
  watched: Record<string, boolean>;
  dismissed: Record<string, string>;
  challenges: Record<string, ChallengeState>;
}

export interface GapDetail {
  gap: Gap;
  projectId: string;
  papers: Paper[];
  candidates: Array<{ paper: string; year: number; authors: string; match: string }>;
}

export interface HealthInfo {
  ok: boolean;
  mongo: boolean;
  llm: { providers: string[]; calls: number; cacheHits: number };
  openalex: boolean;
  semanticScholar: boolean;
  auth: boolean;
  usageToday: unknown;
}

export interface AssistantRequest {
  question: string;
  projectId?: string;
  gapId?: string;
  /** A paper of the map for the assistant to read (only when the server has paper reading on). */
  paperId?: string;
  history?: Array<{ role: 'user' | 'assistant'; text: string }>;
}

// ---------------------------------------------------------------- endpoints

export const api = {
  listProjects: () => get<ProjectSummary[]>('/api/projects'),
  createProject: (topic: string, goal: Goal, window: [number, number]) =>
    post<Project>('/api/projects', { topic, goal, window }),
  getProject: (id: string) => get<Project>(`/api/projects/${enc(id)}`),
  deleteProject: (id: string) => request<{ ok: boolean }>('DELETE', `/api/projects/${enc(id)}`),
  proposeScope: (id: string) => post<Project>(`/api/projects/${enc(id)}/scope`),
  saveScope: (id: string, dims: Dimension[]) => request<Project>('PUT', `/api/projects/${enc(id)}/scope`, { dims }),
  startBuild: (id: string) => post<{ buildId: string }>(`/api/projects/${enc(id)}/build`),
  getBuild: (id: string) => get<BuildJob>(`/api/projects/${enc(id)}/build`),
  papersCounts: (id: string, x: string, y: string) =>
    get<{ x: string; y: string; counts: Record<string, number> }>(`/api/projects/${enc(id)}/papers?x=${enc(x)}&y=${enc(y)}`),
  papersInCell: (id: string, x: string, y: string, cell: string) =>
    get<Paper[]>(`/api/projects/${enc(id)}/papers?x=${enc(x)}&y=${enc(y)}&cell=${enc(cell)}`),
  visit: (id: string) => post<{ ok: boolean }>(`/api/projects/${enc(id)}/visit`),

  listGaps: (projectId: string) => get<Gap[]>(`/api/projects/${enc(projectId)}/gaps`),
  getGap: (gapId: string) => get<GapDetail>(`/api/gaps/${enc(gapId)}`),
  watch: (gapId: string, watched: boolean) => post<{ watched: boolean }>(`/api/gaps/${enc(gapId)}/watch`, { watched }),
  dismiss: (gapId: string, reason: string) => post<{ dismissed: string }>(`/api/gaps/${enc(gapId)}/dismiss`, { reason }),
  restore: (gapId: string) => post<{ ok: boolean }>(`/api/gaps/${enc(gapId)}/restore`),
  challenge: (gapId: string, doi: string) => post<{ state: 'checking' }>(`/api/gaps/${enc(gapId)}/challenge`, { doi }),
  getChallenge: (gapId: string) => get<ChallengeState>(`/api/gaps/${enc(gapId)}/challenge`),
  flags: () => get<ServerFlags>('/api/flags'),
  watchlist: () => get<{ gaps: Array<{ gap: Gap; projectId: string; topic: string }>; events: WatchEvent[] }>('/api/watchlist'),

  ask: (req: AssistantRequest) => post<Reply>('/api/assistant', req),

  // Guided scoping (docs/API.md, "Scoping conversation").
  startConversation: (topic: string) => post<Conversation>('/api/conversations', { topic }),
  getConversation: (projectId: string) => get<Conversation>(`/api/projects/${enc(projectId)}/conversation`),
  answerQuestion: (projectId: string, questionId: string, answer: Answer) =>
    post<Conversation>(`/api/projects/${enc(projectId)}/conversation/answer`, { questionId, answer }),
  finishConversation: (projectId: string) => post<Project>(`/api/projects/${enc(projectId)}/conversation/finish`),

  // Refining a built map.
  suggestSplit: (projectId: string, dimId: string, valueId: string) =>
    post<Question>(`/api/projects/${enc(projectId)}/split/suggest`, { dimId, valueId }),
  split: (projectId: string, dimId: string, valueId: string, into: string[]) =>
    post<{ buildId: string }>(`/api/projects/${enc(projectId)}/split`, { dimId, valueId, into }),
  /** URL of a downloadable gap report (md) or reference list (bib). */
  /** A plain link cannot send the sign-in header, so the token travels in the URL (the server accepts ?token=). */
  exportUrl: async (gapId: string, format: 'bib' | 'md') => {
    const token = tokenGetter ? await tokenGetter() : null;
    return `${BASE}/api/gaps/${enc(gapId)}/export?format=${format}${token ? `&token=${encodeURIComponent(token)}` : ''}`;
  },
  health: () => get<HealthInfo>('/api/health'),
};

// ---------------------------------------------------------------- build events (SSE)

export type BuildHandlers = {
  [K in keyof BuildEventMap]?: (data: BuildEventMap[K]) => void;
} & {
  /** The connection cannot be re-established (EventSource gave up). */
  lost?: () => void;
};

const BUILD_EVENTS: Array<keyof BuildEventMap> = ['stage', 'counters', 'years', 'cells', 'log', 'done', 'error'];

/**
 * Follows a build. EventSource reconnects by itself and resends Last-Event-ID, so
 * the server replays only what was missed. The stream is closed after done/error.
 */
export function openBuildEvents(projectId: string, handlers: BuildHandlers): () => void {
  let es: EventSource | null = null;
  let closed = false;
  const close = () => {
    closed = true;
    es?.close();
  };

  void (async () => {
    const token = tokenGetter ? await tokenGetter() : null;
    if (closed) return;
    const url = `${BASE}/api/projects/${enc(projectId)}/build/events${token ? `?token=${enc(token)}` : ''}`;
    const source = new EventSource(url);
    es = source;
    for (const type of BUILD_EVENTS) {
      source.addEventListener(type, (ev) => {
        // A bare "error" without data is the connection dropping, not a build error.
        if (!(ev instanceof MessageEvent) || typeof ev.data !== 'string') {
          if (type === 'error' && source.readyState === EventSource.CLOSED && !closed) handlers.lost?.();
          return;
        }
        let data: unknown;
        try {
          data = JSON.parse(ev.data);
        } catch {
          return;
        }
        (handlers[type] as ((d: unknown) => void) | undefined)?.(data);
        if (type === 'done' || type === 'error') close();
      });
    }
  })();

  return close;
}
