"""采集层：online（跑真实检索链路）/ offline（读已有结果）。

- online：对每个 question 调用 query_app.invoke(state)，从返回 state 抽取
  answer / contexts（见 context_extract），组装 EvalSample，落盘 samples.jsonl。
- offline：直接读已采集的 samples.jsonl，跳过 RAG 执行，只做评估。

Mongo 历史隔离：
- eval_persist_history=False（默认）时，评估跑图会写 Mongo 历史污染真实数据。
  本模块在跑图前将 n07 的 save_chat_message 替换为 no-op 桩（零侵入，不动业务代码）。
- eval_persist_history=True 时保持原行为（写历史）。
"""

import json
import logging
import os
from typing import List, Dict, Any

from eval.models import EvalSample
from eval.context_extract import extract_local_contexts

logger = logging.getLogger(__name__)

# 预置查询状态的可覆盖键（其余用默认 state 补全）
_INPUT_STATE_KEYS = ("session_id", "request_id", "original_query")


def _patch_history_off(persist_history: bool) -> None:
    """persist_history=False 时把 n07 的历史写入替换为 no-op 桩。

    必须在首次跑图前调用。仅当 persist_history=False 才 patch。
    """
    if persist_history:
        return
    try:
        import agent.query_process.node.n07_answer_output_node as n07
        if getattr(n07, "save_chat_message", None) is not None:
            n07.save_chat_message = _noop_save_chat_message
            logger.info("评估模式：已禁用 n07 Mongo 历史写入（eval_persist_history=false）")
    except ImportError:
        # n07 已 import 时不会走到这；此处兜底不阻断
        logger.warning("无法 patch n07 历史写入（模块导入异常），评估可能写 Mongo")


def _noop_save_chat_message(*args, **kwargs):
    """历史写入 no-op 桩（评估用）。"""
    return None


def run_online(questions: List[EvalSample], limit: int = 0,
               persist_history: bool = False,
               include_web: bool = False,
               session_prefix: str = "eval") -> List[EvalSample]:
    """在线跑检索链路并采集评估样本。

    Args:
        questions: 加载自测试集的样本（使用其 user_input 作为 query）。
        limit: 采样条数上限（0 = 全部）。
        persist_history: 是否写 Mongo 历史。
        include_web: 是否把联网内容计入上下文。
        session_prefix: 评估会话 ID 前缀（避免与生产会话冲突）。

    Returns:
        采集完成的 EvalSample 列表。
    """
    if not questions:
        logger.warning("无可评估的问题，online 采集跳过")
        return []

    sampled = questions if limit <= 0 else questions[:limit]
    _patch_history_off(persist_history)

    from agent.query_process.main_graph import query_app

    results: List[EvalSample] = []
    total = len(sampled)
    for i, sample in enumerate(sampled, start=1):
        question = sample.user_input
        logger.info("[%d/%d] 运行 RAG pipeline: %s", i, total, question[:30])
        try:
            input_state: Dict[str, Any] = {
                "original_query": question,
                "session_id": f"{session_prefix}_{i}",
                "request_id": "",  # 命令行/评估不走流式
                "history": [],
                "params": {},
            }
            result_state = query_app.invoke(input_state)

            answer = str(result_state.get("answer") or "").strip()
            contexts = extract_local_contexts(result_state, include_web=include_web)
            meta = {"no_context": not contexts}
            results.append(EvalSample(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
                reference=sample.reference,
                destination=sample.destination,
                intent=sample.intent,
                meta={**sample.meta, **meta},
            ))
        except Exception as e:  # noqa: BLE001 单样本失败不中断整体
            logger.error("处理问题失败 '%s': %s", question, e)
            results.append(EvalSample(
                user_input=question,
                response="Error generating response",
                retrieved_contexts=[],
                reference=sample.reference,
                destination=sample.destination,
                intent=sample.intent,
                meta={**sample.meta, "no_context": True, "error": str(e)},
            ))
    return results


def save_samples(samples: List[EvalSample], output_path: str) -> str:
    """把在线采集结果落盘为 samples.jsonl（供 offline 复用）。"""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
    logger.info("已保存采集样本: %s (%d 条)", output_path, len(samples))
    return output_path
