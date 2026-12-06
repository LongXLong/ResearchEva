import { defineConfig } from "vite";
import { resolve } from "node:path";

// Bind to loopback; proxy /api to the local backend (port 8010 by default).
// The launcher sets RESEARCH_EVA_BACKEND_PORT and RESEARCH_EVA_FRONTEND_PORT.
const backendPort = process.env.RESEARCH_EVA_BACKEND_PORT || "8010";
const frontendPort = Number(process.env.RESEARCH_EVA_FRONTEND_PORT || "5174");

export default defineConfig({
  server: {
    host: "127.0.0.1",
    port: frontendPort,
    strictPort: true,
    proxy: {
      "/api": {
        target: `http://127.0.0.1:${backendPort}`,
        changeOrigin: true,
      },
    },
  },
  build: {
    rollupOptions: {
      input: {
        index: resolve(__dirname, "index.html"),
        workbench: resolve(__dirname, "plan5/index.html"),
      },
    },
  },
});
