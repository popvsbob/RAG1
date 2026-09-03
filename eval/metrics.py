"""指标注册表：ragas collections 指标 + 字段反射 + 可用性判定。

设计要点（防 ragas 小版本升级碎裂）：
- 用 inspect.signature(metric.ascore) 反射参数名，从样本字段映射中按名取值；
  缺字段则该指标整条样本跳过并记 skipped_reason，而非崩溃。
- ascore 返回 MetricResult 对象（0.4.x）或裸 float，统一提取数值。
- 无 reference 时：context_recall 整轮跳过标 n/a；context_precision 自动改用
  ContextPrecisionWithoutReference。
"""

import inspect
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

# 确保 ragas 兼容补丁已应用（修复 0.4.3 与新版 langchain-community 的 vertexai 导入不兼容）
from eval._ragas_compat import patch_ragas_compat

patch_ragas_compat()

logger = logging.getLogger(__name__)

# 指标描述（报告展示用）
_METRIC_DESC = {
    "faithfulness": "答案是否可由检索上下文推出（忠实度）",
    "answer_relevancy": "答案是否切题（答案相关性）",
    "context_precision": "有用上下文是否排在前列（上下文精确率）",
    "context_recall": "检索是否覆盖参考答案所需信息（上下文召回率）",
}

# 指标名 → ragas collections 类构造器（依赖 judge 提供 llm/embeddings）
# key 为 CLI/配置里使用的指标名
_METRIC_SPECS = {
    "faithfulness": ("Faithfulness", ["llm"]),
    "answer_relevancy": ("AnswerRelevancy", ["llm", "embeddings"]),
    "context_precision": ("ContextPrecisionWithReference", ["llm"]),   # 有 reference 用带参考版
    "context_recall": ("ContextRecall", ["llm"]),
}


def list_supported_metrics() -> List[str]:
    return list(_METRIC_SPECS.keys())


def get_metric_description(metric_name: str) -> str:
    return _METRIC_DESC.get(metric_name, "")


def _import_metric_class(metric_name: str):
    """延迟导入 ragas collections 指标类。"""
    from ragas.metrics.collections import (
        Faithfulness,
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextPrecisionWithoutReference,
        ContextRecall,
    )
    mapping = {
        "Faithfulness": Faithfulness,
        "AnswerRelevancy": AnswerRelevancy,
        "ContextPrecisionWithReference": ContextPrecisionWithReference,
        "ContextPrecisionWithoutReference": ContextPrecisionWithoutReference,
        "ContextRecall": ContextRecall,
    }
    return mapping[metric_name]


class MetricHandle:
    """一个已实例化的指标及其字段反射信息。

    对 context_precision：持有 With/Without 两个实例，采样时按样本 reference 动态选择。
    """

    def __init__(self, name: str, metric_obj: Any, required_fields: Tuple[str, ...], desc: str,
                 alt_obj: Any = None, alt_fields: Tuple[str, ...] = ()):
        self.name = name
        self.metric = metric_obj
        self.required_fields = required_fields
        self.desc = desc
        # context_precision 无参考时的备用实例（WithoutReference）
        self.alt_obj = alt_obj
        self.alt_fields = alt_fields

    def _pick(self, sample_dict: Dict[str, Any]):
        """按样本字段选择实例。无 reference 且存在备用 → 用备用。"""
        if self.alt_obj is not None and not sample_dict.get("reference"):
            return self.alt_obj, self.alt_fields
        return self.metric, self.required_fields

    def sample_mapping(self, sample_dict: Dict[str, Any]) -> Dict[str, Any]:
        """按反射字段名从样本取值；缺必需字段返回空映射（调用方据此跳过）。"""
        obj, fields = self._pick(sample_dict)
        mapping = {}
        for f in fields:
            if f not in sample_dict:
                return {}
            mapping[f] = sample_dict[f]
        return mapping

    async def ascore(self, sample_dict: Dict[str, Any], kwargs: Dict[str, Any]) -> Optional[float]:
        """调用实际选定的指标并提取数值。"""
        obj, _ = self._pick(sample_dict)
        result = await obj.ascore(**kwargs)
        if hasattr(result, "value"):
            return float(result.value)
        return float(result)


def _build_field_map(sample_dict: Dict[str, Any]) -> Dict[str, Any]:
    """把 EvalSample 字典映射为指标入参命名空间。

    统一字段：user_input / response / retrieved_contexts / reference。
    缺失的 reference 用 None（触发无参考分支），其余缺字段保留 None。
    """
    return {
        "user_input": sample_dict.get("user_input") or "",
        "response": sample_dict.get("response") or "",
        "retrieved_contexts": sample_dict.get("retrieved_contexts") or [],
        "reference": sample_dict.get("reference"),  # None 表示无参考
    }


def build_metric_handles(metric_names: List[str], llm=None, embeddings=None) -> List[MetricHandle]:
    """构造指标句柄列表（含字段反射）。

    - context_precision：同时构造 WithReference（有 reference 用）与
      WithoutReference（无 reference 用），采样时自动择一。
    - context_recall：需要 reference，无 reference 时该指标整轮标 n/a（由调用方处理）。
    """
    from ragas.metrics.collections.base import BaseMetric  # 触发 ragas 依赖检查（更友好）

    handles: List[MetricHandle] = []
    for name in metric_names:
        if name not in _METRIC_SPECS:
            logger.warning("跳过未知指标: %s（支持: %s）", name, list_supported_metrics())
            continue

        if name == "context_precision":
            cls_with = _import_metric_class("ContextPrecisionWithReference")
            cls_without = _import_metric_class("ContextPrecisionWithoutReference")
            obj_with = cls_with(llm=llm)
            obj_without = cls_without(llm=llm)
            fields_with = _reflect_fields(obj_with, name)
            fields_without = _reflect_fields(obj_without, name)
            handles.append(MetricHandle(
                name=name,
                metric_obj=obj_with,
                required_fields=fields_with,
                desc=_METRIC_DESC.get(name, ""),
                alt_obj=obj_without,
                alt_fields=fields_without,
            ))
            continue

        cls_name, spec_args = _METRIC_SPECS[name]
        cls = _import_metric_class(cls_name)
        kwargs = {arg: (llm if arg == "llm" else embeddings) for arg in spec_args}
        obj = cls(**kwargs)
        required = _reflect_fields(obj, name)
        handles.append(MetricHandle(
            name=name,
            metric_obj=obj,
            required_fields=required,
            desc=_METRIC_DESC.get(name, ""),
        ))
    return handles


def _reflect_fields(obj, metric_name: str) -> Tuple[str, ...]:
    """反射指标 ascore 入参名（排除 self）；失败回退到已知签名。"""
    try:
        sig = inspect.signature(obj.ascore)
        fields = tuple(p for p in sig.parameters if p != "self")
        return fields or _fallback_fields(metric_name)
    except (TypeError, ValueError):
        return _fallback_fields(metric_name)


def _fallback_fields(metric_name: str) -> Tuple[str, ...]:
    """反射失败时的字段回退。"""
    return {
        "faithfulness": ("user_input", "response", "retrieved_contexts"),
        "answer_relevancy": ("user_input", "response"),
        "context_precision": ("user_input", "reference", "retrieved_contexts"),
        "context_recall": ("user_input", "reference", "retrieved_contexts"),
    }[metric_name]
