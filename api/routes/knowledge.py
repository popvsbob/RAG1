"""知识库导入路由（§5.7，2 个接口）

- POST /api/knowledge/upload  → 上传文件，异步导入，返回 {task_id}
- GET  /api/knowledge/tasks/{task_id} → 任务进度轮询（TaskInfo JSON）
"""

import logging
import os
import uuid

from fastapi import APIRouter, UploadFile, File

from conf.config import get_config
from api.deps import raise_http
from api.task_manager import get_task_manager

logger = logging.getLogger("api.routes.knowledge")

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])

# 上传白名单（D13，与导入链路 n01 _SUPPORTED_SUFFIXES 对齐）
ALLOWED_SUFFIXES = {".pdf", ".md", ".docx", ".xlsx", ".csv"}


@router.post("/upload")
async def upload_knowledge(file: UploadFile = File(...)):
    """上传知识库文件并异步导入。

    - 校验扩展名白名单 + 大小上限 → 落盘 temp-files/uploads/{task_id}/{原文件名}
      → 线程池提交导入 → 立即返回 {task_id}（前端轮询任务进度）。
    - 队列已满时返回 429。
    """
    cfg = get_config()
    original_name = (file.filename or "").strip()
    if not original_name:
        raise_http(400, "未提供文件名")

    # 扩展名白名单校验
    suffix = os.path.splitext(original_name)[1].lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise_http(400, f"不支持的文件类型 {suffix or '(无扩展名)'}，仅支持 {sorted(ALLOWED_SUFFIXES)}")

    # 读取内容（限制内存/大小）
    content = await file.read()
    max_bytes = cfg.max_upload_size_mb * 1024 * 1024
    if len(content) == 0:
        raise_http(400, "文件为空")
    if len(content) > max_bytes:
        raise_http(413, f"文件过大，上限 {cfg.max_upload_size_mb}MB")

    # 落盘
    task_id = uuid.uuid4().hex
    task_dir = os.path.join(cfg.upload_dir, task_id)
    os.makedirs(task_dir, exist_ok=True)
    # 防路径穿越：仅用 basename
    safe_name = os.path.basename(original_name)
    dest_path = os.path.join(task_dir, safe_name)
    with open(dest_path, "wb") as f:
        f.write(content)

    # 提交任务
    manager = get_task_manager()
    queued_task_id = manager.submit(
        file_path=dest_path,
        file_name=original_name,
        file_size=len(content),
        file_dir=task_dir,
    )
    if queued_task_id is None:
        raise_http(429, "导入任务队列已满，请稍后再试")

    return {"task_id": queued_task_id}


@router.get("/tasks/{task_id}")
def get_task(task_id: str):
    """查询导入任务进度（前端轮询）。

    任务不存在（含服务重启后内存丢失）→ 404，前端提示"任务已失效，请重新上传"。
    """
    data = get_task_manager().get_dict(task_id)
    if data is None:
        raise_http(404, "任务不存在或已失效，请重新上传")
    return data
