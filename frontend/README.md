# Trip RAG 前端

基于 Vue 3 + Vite + TypeScript + Element Plus 的知识库问答前端界面。

## 开发

```bash
npm install
npm run dev      # 开发服务器 http://localhost:5173
```

## 构建

```bash
npm run build    # vue-tsc 类型检查 + vite 生产构建，产物输出到 dist/
npm run preview  # 本地预览生产构建
```

## 说明

- 开发模式下 `/api` 前缀请求自动代理到后端 `http://localhost:8200`（见 `vite.config.ts`）
- 聊天流式回答走 SSE（原生 fetch），其余接口走 axios
- 页面：ChatView（多会话聊天）、KnowledgeView（知识库文档上传）
