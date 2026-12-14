import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// `npm run dev` proxies /api to the Python engine (python -m quantdb serve),
// so setting the engine URL to "/" in Settings uses it without CORS.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': process.env.QUANTDB_API ?? 'http://127.0.0.1:8000' },
  },
});
