import { useEffect } from 'react';
import { useStore } from './storeCore';

/** The full project for a page: fetches it when needed and reports loading or failure. */
export function useProject(id: string | undefined) {
  const store = useStore();
  const state = store.projectState(id);
  useEffect(() => {
    if (id) void store.loadProject(id);
  }, [id]);
  return {
    p: state === 'ready' ? store.project(id) : undefined,
    state,
    retry: () => {
      if (id) void store.loadProject(id, true);
    },
  };
}
