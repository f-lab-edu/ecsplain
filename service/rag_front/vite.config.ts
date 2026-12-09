import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// 개발 서버(npm run dev)에서 /api/* 요청을 FastAPI 로 넘김.
// 운영에서는 Caddy 가 같은 일을 함 (docker/Caddyfile).
// 다른 주소의 API 를 쓰려면: API_TARGET=http://<서버>:8000 npm run dev
const apiTarget = process.env.API_TARGET ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: apiTarget,
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
