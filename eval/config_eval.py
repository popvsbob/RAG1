"""评估配置读取层。

统一从 conf.config 的 AppConfig 读取评估相关配置，不在本模块引入新的配置体系。
提供便捷的属性访问，并缓存单例（与项目 get_config() 风格一致）。
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class EvalConfig:
    """评估配置的便捷封装（从 conf.config 派生）。"""

    judge_provider: str = "cloud"          # cloud / local
    judge_model: str = "qwen-plus"         # 裁判模型
    judge_base_url: str = ""               # 空则回落
    judge_api_key: str = ""                # 空则回落
    judge_mode: str = "md_json"            # instructor 模式
    embedding_provider: str = "bge_m3"     # bge_m3 / cloud
    embedding_model: str = "text-embedding-v3"
    concurrency: int = 4                   # 指标并发上限
    timeout_s: int = 60                     # 单指标超时
    retry_times: int = 2                    # 失败重试次数
    include_web: bool = False               # 联网内容是否计入上下文
    persist_history: bool = False           # 跑图是否写 Mongo 历史
    metrics: List[str] = None               # 启用指标（逗号拆分）
    dataset_path: str = ""                  # 测试集路径（JSONL 需自备，不入库；为空时告警提示）
    report_dir: str = "eval/reports"
    cache_dir: str = ".cache/ragas"

    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["faithfulness", "answer_relevancy",
                            "context_precision", "context_recall"]


_eval_config: Optional[EvalConfig] = None


def get_eval_config() -> EvalConfig:
    """懒加载全局评估配置单例（读 conf.config 派生）。"""
    global _eval_config
    if _eval_config is None:
        from conf.config import get_config

        cfg = get_config()
        _eval_config = EvalConfig(
            judge_provider=cfg.eval_judge_provider,
            judge_model=cfg.eval_judge_model,
            judge_base_url=cfg.eval_judge_base_url,
            judge_api_key=cfg.eval_judge_api_key,
            judge_mode=cfg.eval_judge_mode,
            embedding_provider=cfg.eval_embedding_provider,
            embedding_model=cfg.eval_embedding_model,
            concurrency=cfg.eval_concurrency,
            timeout_s=cfg.eval_timeout_s,
            retry_times=cfg.eval_retry_times,
            include_web=cfg.eval_include_web,
            persist_history=cfg.eval_persist_history,
            metrics=[m.strip() for m in cfg.eval_metrics.split(",") if m.strip()],
            dataset_path=cfg.eval_dataset_path,
            report_dir=cfg.eval_report_dir,
            cache_dir=cfg.eval_cache_dir,
        )
    return _eval_config
