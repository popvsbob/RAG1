"""SSE 帧编码工具（§5.3，手写，不引 sse-starlette）

- 事件帧：`data: {json}\n\n`
- 心跳帧：`: ping\n\n`（防代理断连）
- envelope 统一：`{"type": "<事件类型>", ...}`
"""

import json
from typing import Any, Dict

# ==================== 事件类型常量 ====================
EVENT_STATUS = "status"   # 节点进入/退出 {node, stage: start|end}
EVENT_TOKEN = "token"     # n07 流式增量文本 {delta}
EVENT_DONE = "done"       # 图正常结束 {session_id, message_id, intent, params, answer, sources}
EVENT_ERROR = "error"     # 图执行异常 {message}

# ==================== 帧编码 ====================

def sse_data(event: Dict[str, Any]) -> str:
    """将事件 dict 编码为 SSE data 帧（含结尾空行）。

    Args:
        event: 事件字典。

    Returns:
        `data: {json}\n\n` 字符串。
    """
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def sse_ping() -> str:
    """心跳帧（注释帧，避免被前端误当 data）。"""
    return ": ping\n\n"


def status_event(node: str, stage: str) -> Dict[str, Any]:
    """构造 status 事件。

    Args:
        node: 节点名（BaseNode.name）。
        stage: "start" | "end"。

    Returns:
        status 事件字典。
    """
    return {"type": EVENT_STATUS, "node": node, "stage": stage}


def token_event(delta: str) -> Dict[str, Any]:
    """构造 token 事件。

    Args:
        delta: 增量文本。

    Returns:
        token 事件字典。
    """
    return {"type": EVENT_TOKEN, "delta": delta}


def done_event(session_id: str, message_id: str, intent: str,
               params: Dict[str, Any], answer: str, sources: list) -> Dict[str, Any]:
    """构造 done 事件。

    注意：按 D10 单层决策，图片仅由答案文本内 markdown 渲染，**不输出 images 字段**。

    Args:
        session_id: 会话 ID。
        message_id: 消息 ID（n07 未回传时为空串，前端可忽略）。
        intent: 意图。
        params: 参数快照。
        answer: 答案全文（反问/纯闲聊无 token 事件，前端必须用此字段渲染）。
        sources: 结构化引用来源。

    Returns:
        done 事件字典。
    """
    return {
        "type": EVENT_DONE,
        "session_id": session_id,
        "message_id": message_id,
        "intent": intent,
        "params": params,
        "answer": answer,
        "sources": sources,
    }


def error_event(message: str) -> Dict[str, Any]:
    """构造 error 事件。

    Args:
        message: 错误描述。

    Returns:
        error 事件字典。
    """
    return {"type": EVENT_ERROR, "message": message}
