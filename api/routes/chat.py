"""对话流式路由（§5.6，核心）

POST /api/chat/stream → SSE（text/event-stream）

处理流程：
1. 校验 session_id 已存在、query 非空且 ≤ chat_query_max_chars 字。
2. 构建 state：create_default_state(session_id, original_query, request_id=uuid4())；不传 history（n01 自行加载）。
3. register(request_id, sink) → 图跑在 asyncio.to_thread；节点/n07 通过事件总线投递事件到 asyncio.Queue。
4. SSE 生成器消费队列产帧；图结束组装 done；异常 → error 帧。
5. finally: unregister(request_id)。历史回填由 n07 现有 _write_history 完成，API 层不重复写。
"""

import asyncio
import json
import logging
import uuid

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from conf.config import get_config
from api.sse_util import (
    sse_data,
    sse_ping,
    done_event,
    error_event,
)
from utils.mongo_history_util import session_exists
from utils.stream_bus_util import register, unregister

logger = logging.getLogger("api.routes.chat")

router = APIRouter(prefix="/api/chat", tags=["chat"])

# 图完成哨兵（与真实事件区分）
_END = object()


class ChatStreamRequest(BaseModel):
    session_id: str = Field(..., description="会话 ID")
    query: str = Field(..., description="用户问题")


@router.post("/stream")
async def chat_stream(req: ChatStreamRequest):
    """对话流式接口（SSE）。"""
    cfg = get_config()

    # 1. 校验
    session_id = (req.session_id or "").strip()
    query = (req.query or "").strip()
    if not session_id:
        return __err_json(400, "session_id 不能为空")
    if not query:
        return __err_json(400, "query 不能为空")
    if len(query) > cfg.chat_query_max_chars:
        return __err_json(400, f"query 长度超过上限 {cfg.chat_query_max_chars} 字")
    # 会话必须已存在
    if not session_exists(session_id):
        return __err_json(404, "会话不存在，请重建会话")

    # 2. 构建 state
    from agent.query_process.state import create_default_state
    from agent.query_process.main_graph import query_app

    request_id = uuid.uuid4().hex
    state = create_default_state(
        session_id=session_id,
        original_query=query,
        request_id=request_id,
    )

    # 3. 事件队列 + 注册总线
    queue: "asyncio.Queue" = asyncio.Queue()
    loop = asyncio.get_running_loop()
    register(request_id, lambda rid, ev: loop.call_soon_threadsafe(queue.put_nowait, ev))

    async def run_graph():
        """在线程池跑图，结束投递哨兵。"""
        try:
            final_state = await asyncio.to_thread(query_app.invoke, state)
            loop.call_soon_threadsafe(queue.put_nowait, _END)
            return final_state
        except Exception as e:
            logger.exception("图执行异常 request_id=%s", request_id)
            loop.call_soon_threadsafe(
                queue.put_nowait, error_event(str(e) or "图执行失败"))
            loop.call_soon_threadsafe(queue.put_nowait, _END)
            return {}

    graph_task = asyncio.create_task(run_graph())

    async def event_generator():
        """SSE 生成器：消费队列产帧，心跳防断连。"""
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=cfg.sse_heartbeat_interval_s)
                except asyncio.TimeoutError:
                    yield sse_ping()  # 心跳
                    continue

                if event is _END:
                    break
                yield sse_data(event)

            # 图结束：组装 done（从 final state 取，D10 单层：无 images）
            final_state = graph_task.result()
            final_state = final_state or {}
            done = done_event(
                session_id=session_id,
                message_id="",
                intent=final_state.get("intent") or "",
                params=final_state.get("params") or {},
                answer=final_state.get("answer") or "",
                sources=final_state.get("sources") or [],
            )
            yield sse_data(done)
        finally:
            if not graph_task.done():
                graph_task.cancel()
            unregister(request_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def __err_json(code: int, message: str):
    """构造标准 REST 错误（不走 SSE，直接 JSON 返回）。"""
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=code, content={"code": code, "message": message})
