import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// Dev: `npm run dev` proxies /api to the FastAPI server (uvicorn backend.main:app --port 8000).
// Production on Vercel: /api is rewritten to the Python function by vercel.json (same origin, no CORS).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: process.env.VITE_DEV_API_TARGET || "http://127.0.0.1:8000", changeOrigin: true },
    },
  },
  build: { outDir: "dist", chunkSizeWarningLimit: 1200 },
  test: { environment: "jsdom", globals: true, setupFiles: "./src/test/setup.js", css: false },
});
