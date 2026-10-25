/** `VITE_DEMO=1` runs the UI on generated demo data; anything else talks to the API. */
export const DEMO = ['1', 'true'].includes(String(import.meta.env.VITE_DEMO ?? '').toLowerCase());
