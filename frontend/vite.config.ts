import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { fileURLToPath, URL } from 'node:url'

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      // 之后写 import xxx from '@/api/http' 里的 @ 就代表 src 目录
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    port: 5173,
    proxy: {
      // 前端所有 /api 开头的请求都转发给后端，解决跨域
      '/api': {
        target: 'http://localhost:8200', // ← 后端地址占位，以后只改这一行
        changeOrigin: true,
        // 不写 rewrite：约定后端路由统一带 /api 前缀（如 @app.post("/api/chat")）
      },
    },
  },
})
