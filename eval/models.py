"""评估模块轻量数据结构。

与 ragas 的 SingleTurnSample 对齐，但保持独立、无外部依赖，便于全桩冒烟。
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional


@dataclass
class EvalSample:
    """一条待评估样本（在线采集或离线加载）。"""

    user_input: str                          # 用户问题（必填）
    response: str = ""                       # RAG 生成答案
    retrieved_contexts: List[str] = field(default_factory=list)  # 实际进 prompt 的本地上下文
    reference: Optional[str] = None          # 参考答案（可为空）
    destination: Optional[str] = None        # 目的地（仅报告分组用）
    intent: Optional[str] = None             # 意图（仅报告分组用）
    meta: Dict[str, Any] = field(default_factory=dict)  # 扩展信息（no_context 等标记）

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MetricScore:
    """单条样本 × 单指标的得分结果。"""

    sample_idx: int
    metric: str
    score: Optional[float]     # None 表示失败/跳过
    status: str = "ok"         # ok / failed / skipped / n/a
    reason: str = ""


@dataclass
class EvalResult:
    """单个指标在全部样本上的聚合结果。"""

    metric: str
    values: List[Optional[float]]      # 每样本得分（None = 失败/跳过）
    mean: Optional[float]              # 均值（跳过 nan/n/a）
    n_success: int                     # 成功条数
    n_total: int                       # 总条数（含失败）
    status: str = "ok"                 # ok / all_failed / n/a
    description: str = ""              # 指标说明

    def success_ratio(self) -> float:
        return self.n_success / self.n_total if self.n_total else 0.0
