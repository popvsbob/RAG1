"""会话管理路由（§5.5，4 个接口）

- POST   /api/sessions                → 创建会话，返回 {session_id}
- GET    /api/sessions?limit=50       → 会话列表 {items: [...]}
- GET    /api/sessions/{id}/messages  → 会话消息（分页）{items: [...]}
- DELETE /api/sessions/{id}           → 删除会话 {deleted: true}
"""

import logging
import uuid

from fastapi import APIRouter, Query

from utils.mongo_history_util import (
    create_session,
    list_sessions,
    get_session_messages,
    delete_session,
)
from api.deps import raise_http

logger = logging.getLogger("api.routes.sessions")

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.post("")
def create_session_route():
    """创建会话。服务端生成 session_id（uuid4 hex），前端持久化到 localStorage。

    落库失败（存储不可用）必须显式报错，避免前端拿到一个未持久化的 session_id
    （该会话在 Mongo 恢复后会被 session_exists 判为不存在）。
    """
    session_id = uuid.uuid4().hex
    if not create_session(session_id):
        raise_http(500, "会话创建失败（存储暂不可用），请稍后重试")
    return {"session_id": session_id}


@router.get("")
def list_sessions_route(limit: int = Query(50, ge=1, le=200)):
    """列出会话列表（按 updated_ts 倒序；title 为空表示无消息的新会话）。"""
    items = list_sessions(limit=limit)
    return {"items": items}


@router.get("/{session_id}/messages")
def get_messages_route(session_id: str, limit: int = Query(20, ge=1, le=100),
                       before_ts: float = Query(None, ge=0)):
    """分页取会话消息（正序返回；before_ts 为向上翻页游标）。"""
    items = get_session_messages(session_id, limit=limit, before_ts=before_ts)
    return {"items": items}


@router.delete("/{session_id}")
def delete_session_route(session_id: str):
    """删除会话（删消息 + 会话文档）。"""
    ok = delete_session(session_id)
    if not ok:
        raise_http(404, f"会话不存在: {session_id}")
    return {"deleted": True}
