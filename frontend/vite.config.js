import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In development the dashboard talks to the backend through this proxy, so the
// browser only ever sees one origin (no CORS, same URLs as in production).
const backend = process.env.AUTONAV_BACKEND || 'http://localhost:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': { target: backend, changeOrigin: true },
      '/ws': { target: backend.replace(/^http/, 'ws'), ws: true },
    },
  },
  build: {
    chunkSizeWarningLimit: 1500,
  },
})
