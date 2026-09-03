"""测试集加载与校验。

输入：eval/datasets/*.jsonl，一行一条：
    {"id": "qa-001", "question": "...", "reference": "...", "destination": "大理", "intent": "qa"}

- question 必填；reference 可空（为空则 context_recall 整轮标 n/a）
- destination / intent 可选，仅用于报告分组统计
- 非法行告警跳过，不中断整体加载
"""

import json
import logging
import os
from typing import List, Dict, Any

from eval.models import EvalSample

logger = logging.getLogger(__name__)


def load_test_samples(jsonl_path: str) -> List[EvalSample]:
    """从 JSONL 加载测试样本。文件不存在或为空时返回空列表并告警。"""
    samples: List[EvalSample] = []
    if not jsonl_path:
        logger.warning("未指定测试集路径")
        return samples
    if not os.path.exists(jsonl_path):
        logger.warning("未找到测试数据文件: %s", jsonl_path)
        return samples

    logger.info("正在从 JSONL 加载测试数据: %s", jsonl_path)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning("第 %d 行 JSON 解析失败，已跳过: %s", line_no, e)
                continue
            sample = _record_to_sample(record, line_no)
            if sample is not None:
                samples.append(sample)

    logger.info("成功加载 %d 条测试用例", len(samples))
    return samples


def _record_to_sample(record: Dict[str, Any], line_no: int) -> EvalSample | None:
    question = str(record.get("question") or "").strip()
    if not question:
        logger.warning("第 %d 行缺少必填字段 question，已跳过", line_no)
        return None

    reference = record.get("reference")
    if reference is not None:
        reference = str(reference).strip() or None

    return EvalSample(
        user_input=question,
        reference=reference,
        destination=(record.get("destination") or "").strip() or None,
        intent=(record.get("intent") or "").strip() or None,
        meta={"id": str(record.get("id") or "").strip() or None},
    )


def load_offline_samples(jsonl_path: str) -> List[EvalSample]:
    """加载在线采集的产物（offline 模式输入）。

    格式：{"user_input","response","retrieved_contexts","reference","meta":{...}}
    """
    samples: List[EvalSample] = []
    if not os.path.exists(jsonl_path):
        logger.warning("未找到离线样本文件: %s", jsonl_path)
        return samples

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning("第 %d 行 JSON 解析失败，已跳过: %s", line_no, e)
                continue
            user_input = str(record.get("user_input") or "").strip()
            if not user_input:
                logger.warning("第 %d 行缺少 user_input，已跳过", line_no)
                continue
            samples.append(EvalSample(
                user_input=user_input,
                response=str(record.get("response") or "").strip(),
                retrieved_contexts=[str(c) for c in (record.get("retrieved_contexts") or []) if str(c).strip()],
                reference=record.get("reference"),
                destination=(record.get("destination") or "").strip() or None,
                intent=(record.get("intent") or "").strip() or None,
                meta=record.get("meta") or {},
            ))
    logger.info("成功加载 %d 条离线样本", len(samples))
    return samples
