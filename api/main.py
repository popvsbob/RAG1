"""FastAPI 应用入口（§5.1/§5.2）

- FastAPI 实例、CORS 预留（开发期 vite proxy 已免跨域，生产再启用）、路由注册、健康检查。
- 启动：`uv run uvicorn api.main:app --host 0.0.0.0 --port 8200`（或 `python -m api.main` 直跑）。
- 路由统一 `/api` 前缀，与 vite proxy 约定 /api → localhost:8200 对齐。
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from conf.config import get_config

logger = logging.getLogger("api.main")


def create_app() -> FastAPI:
    """构建并返回 FastAPI 应用实例。"""
    app = FastAPI(
        title="Trip RAG API",
        description="旅游知识库问答系统后端（导入 + 查询双链路）",
        version="0.1.0",
    )

    # CORS 预留：开发期 vite proxy 已免跨域；生产部署按需启用
    # app.add_middleware(
    #     CORSMiddleware,
    #     allow_origins=["*"],
    #     allow_methods=["*"],
    #     allow_headers=["*"],
    # )

    # 注册路由
    from api.routes.sessions import router as sessions_router
    from api.routes.chat import router as chat_router
    from api.routes.knowledge import router as knowledge_router

    app.include_router(sessions_router)
    app.include_router(chat_router)
    app.include_router(knowledge_router)

    @app.get("/api/health")
    def health():
        """健康检查。"""
        return {"status": "ok"}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_config()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    uvicorn.run("api.main:app", host=cfg.api_host, port=cfg.api_port)
