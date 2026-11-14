import { createContext, useContext } from 'react';
import type { MapCommand } from './assistant';
import type { Dimension, Gap, Goal, Project } from './types';

export type Challenge = { doi: string; state: 'checking' | 'done'; outcome?: string };

export interface Flags {
  watched: Record<string, boolean>;
  dismissed: Record<string, string>;
  challenges: Record<string, Challenge>;
  /** Set-aside gaps the user restored in this session (the server remembers it too). */
  restored: Record<string, true>;
}

/** 'missing' means the project does not exist (or is not yours). */
export type ProjectState = 'loading' | 'ready' | 'error' | 'missing';

/** What pages see. The demo store and the API store both implement it. */
export interface Store {
  mode: 'demo' | 'api';
  /** State of the projects list; always 'ready' in demo mode. */
  listState: 'loading' | 'ready' | 'error';
  reloadList: () => void;
  projects: Project[];
  flags: Flags;
  project: (id: string | undefined) => Project | undefined;
  /** Whether the full project (papers, gaps) is available; 'ready' at once in demo mode. */
  projectState: (id: string | undefined) => ProjectState;
  /** Fetches the full project; `force` refetches even when it is already loaded. */
  loadProject: (id: string, force?: boolean) => Promise<void>;
  createProject: (topic: string, goal: Goal, window: [number, number]) => Promise<string>;
  updateDims: (id: string, dims: Dimension[]) => Promise<void>;
  startBuild: (id: string) => Promise<void>;
  /** Demo mode only: marks the animated build as finished. */
  finishBuild: (id: string) => void;
  /** Tells the server the map was opened, which clears "since your last visit". */
  visit: (id: string) => void;
  toggleWatch: (gapId: string) => void;
  dismissGap: (gapId: string, reason: string) => void;
  restoreGap: (gapId: string) => void;
  challengeGap: (gapId: string, doi: string) => void;
  /** Replaces a value by finer ones and re-runs the checks; the project is then being built again. Not available in demo mode. */
  splitValue: (id: string, dimId: string, valueId: string, into: string[]) => Promise<void>;
  /** Latest instruction from the assistant to the map view; `seq` changes on every command. */
  mapCommand: { seq: number; cmd: MapCommand } | null;
  sendMapCommand: (cmd: MapCommand) => void;
}

export const Ctx = createContext<Store | null>(null);

export function useStore() {
  const s = useContext(Ctx);
  if (!s) throw new Error('useStore must be used inside StoreProvider');
  return s;
}

/** True while a gap is set aside as implausible and has not been restored. */
export function isSetAside(g: Gap, flags: Flags): boolean {
  return !!g.setAside && !flags.restored[g.id];
}

/** Gaps shown on the map and counted; set-aside gaps are never included (they have their own list). */
export function visibleGaps(p: Project, flags: Flags, opts: { includeClosed?: boolean; includeDismissed?: boolean } = {}): Gap[] {
  return p.gaps.filter(
    (g) => !isSetAside(g, flags) && (opts.includeClosed || g.verdict !== 'closed') && (opts.includeDismissed || !flags.dismissed[g.id]),
  );
}
