"""全局事件总线（流式传递机制，D8）

设计决策（替代 contextvars）：不依赖隐式上下文传递，改为"state 显式字段 request_id + 全局注册表"。
- 节点（agent 层）只依赖本模块 emit_by_state(state, event)，从 state 取 request_id 查注册表。
- API 层（api 层）负责 register/unregister，把事件投递进 asyncio.Queue 交给 SSE 生成器。
- 依赖方向：agent→utils、api→utils，agent 层不反向依赖 HTTP 层。

无 request_id 或未注册时 emit 为静默 no-op——保证命令行 __main__ 与冒烟测试（无注册）行为完全不变。
"""

import threading
from typing import Any, Callable, Dict

# 事件投递回调签名：sink(request_id, event_dict)
Sink = Callable[[str, dict], None]

# 全局注册表：{request_id: sink}
_bus: Dict[str, Sink] = {}
_lock = threading.Lock()


def register(request_id: str, sink: Sink) -> None:
    """注册 request_id 对应的事件投递回调。

    Args:
        request_id: 请求唯一标识（由 API 层生成，放入 state）。
        sink: 事件回调，收到 (request_id, event) 时被调用。
    """
    with _lock:
        _bus[request_id] = sink


def unregister(request_id: str) -> None:
    """注销 request_id，释放注册表条目（请求结束 must 调用）。

    Args:
        request_id: 请求唯一标识。
    """
    with _lock:
        _bus.pop(request_id, None)


def emit(request_id: str, event: dict) -> None:
    """按 request_id 投递一个事件（无注册则 no-op）。

    Args:
        request_id: 请求唯一标识。
        event: 事件字典（含 type 字段，见 sse_util 事件类型常量）。
    """
    if not request_id:
        return
    with _lock:
        sink = _bus.get(request_id)
    if sink is not None:
        try:
            sink(request_id, event)
        except Exception:
            # 投递失败不阻断图执行；日志由调用方视需要补充
            pass


def emit_by_state(state: dict, event: dict) -> None:
    """从 state 中取 request_id 投递事件；state 无 request_id 或未注册则 no-op。

    Args:
        state: LangGraph 状态字典（含可选 request_id 字段）。
        event: 事件字典。
    """
    request_id = (state or {}).get("request_id") or ""
    if not request_id:
        return
    emit(request_id, event)


def is_registered(request_id: str) -> bool:
    """判断 request_id 是否已注册（n07 据此决定走 stream 还是 invoke）。

    Args:
        request_id: 请求唯一标识。

    Returns:
        True 表示已注册（API 场景，需流式），False 表示无注册（命令行/冒烟场景）。
    """
    if not request_id:
        return False
    with _lock:
        return request_id in _bus
