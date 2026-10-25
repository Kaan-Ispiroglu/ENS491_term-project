import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The FastAPI backend (server.py) runs on :8000; /api calls are proxied to it
// once the real endpoints replace the demo data in src/data.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8000',
    },
  },
});
