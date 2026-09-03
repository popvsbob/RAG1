"""API 公共依赖与标准错误响应（§5.8）

REST 错误统一 `{"code": int, "message": str}`：
- 400 参数错误 / 404 不存在 / 413 超限 / 429 限流 / 500 内部错误。
- SSE 流内错误走 error 事件，不走本模块的 HTTP 错误。
"""

from typing import Any, Dict

from fastapi import HTTPException


def err_resp(code: int, message: str) -> Dict[str, Any]:
    """构造标准错误响应体。

    Args:
        code: HTTP 状态码（也作为业务 code）。
        message: 错误描述。

    Returns:
        `{"code": code, "message": message}`。
    """
    return {"code": code, "message": message}


def raise_http(code: int, message: str):
    """抛出一个 FastAPI HTTPException，响应体为标准错误结构。

    Args:
        code: HTTP 状态码。
        message: 错误描述。
    """
    raise HTTPException(status_code=code, detail=err_resp(code, message))
