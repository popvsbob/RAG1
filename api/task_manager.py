"""导入任务管理器（§5.7，内存态）

- 内存 dict + Lock 管理任务状态；线程池（ThreadPoolExecutor）跑导入图。
- 服务重启即失联（前端轮询 404 时提示"任务已失效，请重新上传"）。
- 任务保留时长由 config.import_task_keep_hours 控制，每次提交时惰性清理过期任务。
"""

import logging
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from conf.config import get_config
from api.node_labels import import_node_label

logger = logging.getLogger("api.task_manager")


@dataclass
class ImportTask:
    """单个导入任务的状态。"""
    task_id: str
    file_name: str
    file_size: int
    status: str                    # pending / running / success / failed
    current_node: str = ""
    node_label: str = ""           # 中文进度文案（node_labels 映射）
    progress: float = 0.0          # 已完成节点事件数 / 预估总节点数（≤1.0）
    chunks_count: int = 0          # 成功后入库块数
    destination: str = ""          # 成功后 n05 识别结果
    error: str = ""
    created_ts: float = field(default_factory=lambda: datetime.now().timestamp())
    updated_ts: float = field(default_factory=lambda: datetime.now().timestamp())

    def to_dict(self) -> Dict[str, Any]:
        """序列化为前端可用的 dict。"""
        return {
            "task_id": self.task_id,
            "file_name": self.file_name,
            "file_size": self.file_size,
            "status": self.status,
            "current_node": self.current_node,
            "node_label": self.node_label,
            "progress": round(self.progress, 4),
            "chunks_count": self.chunks_count,
            "destination": self.destination,
            "error": self.error,
            "created_ts": self.created_ts,
            "updated_ts": self.updated_ts,
        }


class ImportTaskManager:
    """导入任务管理：提交、查询、清理。"""

    def __init__(self, max_workers: int = 2, max_queued: int = 20, keep_hours: int = 24):
        self._tasks: Dict[str, ImportTask] = {}
        self._lock = threading.Lock()
        self._max_workers = max_workers
        self._max_queued = max_queued
        self._keep_hours = keep_hours
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="import-task")

    # ==================== 查询 ====================

    def get(self, task_id: str) -> Optional[ImportTask]:
        """按 task_id 取任务；不存在返回 None。"""
        with self._lock:
            return self._tasks.get(task_id)

    def get_dict(self, task_id: str) -> Optional[Dict[str, Any]]:
        """按 task_id 取任务 dict（前端轮询接口用）。"""
        task = self.get(task_id)
        return task.to_dict() if task else None

    # ==================== 提交 ====================

    def submit(self, file_path: str, file_name: str, file_size: int,
               file_dir: str) -> Optional[str]:
        """提交一个导入任务。

        队列上限校验：当前 pending/running 任务数 ≥ max_queued → 返回 None（拒绝）。
        :return: task_id；若队列已满返回 None。
        """
        self._cleanup_expired()  # 惰性清理过期任务

        with self._lock:
            active = sum(1 for t in self._tasks.values()
                         if t.status in ("pending", "running"))
            if active >= self._max_queued:
                logger.warning("导入任务队列已满（%d），拒绝新任务", active)
                return None

            task_id = uuid.uuid4().hex
            task = ImportTask(task_id=task_id, file_name=file_name, file_size=file_size)
            task.status = "pending"
            task.node_label = import_node_label("entry_node")
            self._tasks[task_id] = task

        # 在线程池外提交，避免持锁期间执行任务
        self._executor.submit(self._run, task_id, file_path, file_dir)
        return task_id

    # ==================== 任务执行体（D9：graph.stream 逐节点采集进度） ====================

    def _run(self, task_id: str, file_path: str, file_dir: str) -> None:
        task = self.get(task_id)
        if task is None:
            return

        self._update(task, status="running", current_node="entry_node",
                    node_label=import_node_label("entry_node"), progress=0.0)
        try:
            from agent.import_process.main_graph import kb_import__graph_app
            from agent.import_process.state import create_default_state

            init_state = create_default_state(
                import_file_path=file_path,
                file_dir=file_dir,
            )
            final_state = None
            event_count = 0
            total_nodes = 7  # 导入图预估节点数（entry→...→import_milvus）
            for event in kb_import__graph_app.stream(init_state):
                for node_name, state_delta in event.items():
                    event_count += 1
                    label = import_node_label(node_name)
                    self._update(task, current_node=node_name, node_label=label,
                                 progress=min(1.0, event_count / total_nodes))
                    final_state = state_delta

            # 成功：从 final state 取入库块数与目的地
            final_state = final_state or {}
            chunks = final_state.get("chunks") or []
            destination = (final_state.get("destination") or "").strip() or "UNKNOWN"
            self._update(task, status="success", chunks_count=len(chunks),
                         destination=destination, progress=1.0,
                         node_label="导入完成")
        except Exception as e:
            logger.exception("导入任务 %s 执行失败", task_id)
            self._update(task, status="failed", error=str(e))

    # ==================== 内部工具 ====================

    def _update(self, task: ImportTask, **fields: Any) -> None:
        """线程安全更新任务字段并刷新 updated_ts。"""
        with self._lock:
            for k, v in fields.items():
                setattr(task, k, v)
            task.updated_ts = datetime.now().timestamp()

    def _cleanup_expired(self) -> None:
        """清理超过保留时长的任务（保留最近 active，删除过期成功/失败任务）。"""
        cutoff = datetime.now().timestamp() - self._keep_hours * 3600
        with self._lock:
            expired = [tid for tid, t in self._tasks.items()
                       if t.status in ("success", "failed") and t.updated_ts < cutoff]
            for tid in expired:
                self._tasks.pop(tid, None)


# ==================== 全局单例 ====================

_task_manager: Optional[ImportTaskManager] = None
_manager_lock = threading.Lock()


def get_task_manager() -> ImportTaskManager:
    """获取任务管理器单例（按 config 参数初始化）。"""
    global _task_manager
    with _manager_lock:
        if _task_manager is None:
            cfg = get_config()
            _task_manager = ImportTaskManager(
                max_workers=cfg.import_task_max_workers,
                max_queued=cfg.import_task_max_queued,
                keep_hours=cfg.import_task_keep_hours,
            )
    return _task_manager
