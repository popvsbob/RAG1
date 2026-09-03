"""编排层：asyncio 并发 + 信号量 + 超时重试 + 汇总。

- 并发：asyncio.Semaphore(EVAL_CONCURRENCY)（默认 4），防止打爆本地 serving。
- 超时/重试：每个 (样本, 指标) 任务套 asyncio.wait_for(timeout=EVAL_TIMEOUT_S)；
  失败重试 EVAL_RETRY_TIMES（指数退避），最终失败记 None 并计入 failed，不中断整轮。
- 汇总：逐指标 mean（跳过 None/n/a）；保留逐样本明细。
- 无 reference 时 context_recall 整轮标 n/a。
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional

from eval.models import EvalSample, MetricScore, EvalResult
from eval.metrics import MetricHandle

logger = logging.getLogger(__name__)


async def _score_one(metric: MetricHandle, sample: Dict, sem: asyncio.Semaphore,
                     timeout_s: float, retry_times: int) -> Optional[float]:
    """单个 (样本, 指标) 打分：限流 + 超时 + 重试；最终失败返回 None。"""
    mapping = metric.sample_mapping(sample)
    if not mapping:
        return None  # 缺字段，调用方记 skipped

    attempt = 0
    delay = 1.0
    while True:
        try:
            async with sem:
                score = await asyncio.wait_for(
                    metric.ascore(sample, mapping), timeout=timeout_s)
            return score
        except asyncio.TimeoutError:
            if attempt >= retry_times:
                logger.warning("指标 %s 超时（样本 idx=%s），已放弃",
                               metric.name, sample.get("_idx"))
                return None
            logger.warning("指标 %s 超时，重试 %d/%d",
                           metric.name, attempt + 1, retry_times)
        except Exception as e:  # noqa: BLE001 单条失败不中断
            if attempt >= retry_times:
                logger.warning("指标 %s 失败（样本 idx=%s）: %s",
                               metric.name, sample.get("_idx"), e)
                return None
            logger.warning("指标 %s 异常，重试 %d/%d: %s",
                           metric.name, attempt + 1, retry_times, e)
        attempt += 1
        await asyncio.sleep(delay)
        delay *= 2.0  # 指数退避


def _has_reference_metric(metric_names: List[str]) -> bool:
    """本批指标是否包含需要 reference 的 context_recall。"""
    return "context_recall" in metric_names


def evaluate(samples: List[EvalSample], handles: List[MetricHandle],
             concurrency: int = 4, timeout_s: float = 60.0,
             retry_times: int = 2) -> Dict[str, object]:
    """执行评估，返回 {results: [...EvalResult], per_sample: [...dict], summary: dict}。

    - 每个 (样本, 指标) 生成一个并发任务，用 Semaphore 限流。
    - context_recall 在整批无 reference 时整轮标 n/a（每样本均记 n/a）。
    """
    metric_names = [h.name for h in handles]
    total = len(samples)
    batch_has_reference = any(s.reference for s in samples)
    recall_na = ("context_recall" in metric_names and not batch_has_reference)

    # 样本字典（注入 _idx 供日志定位），转为指标入参命名空间
    sample_dicts = [_to_sample_dict(s, i) for i, s in enumerate(samples)]

    sem = asyncio.Semaphore(concurrency)

    # 为每条 (样本, 指标) 构造协程
    tasks = []
    for metric in handles:
        # 无 reference 的整批 n/a：直接占位，不调用
        if recall_na and metric.name == "context_recall":
            continue
        for i, sd in enumerate(sample_dicts):
            tasks.append((metric, i, sd))

    # 并发执行
    scores_by_metric: Dict[str, List[Optional[float]]] = {m: [] for m in metric_names}
    statuses: Dict[str, List[str]] = {m: [] for m in metric_names}
    reasons: Dict[str, List[str]] = {m: [] for m in metric_names}

    async def _run_all():
        for metric in handles:
            scores_by_metric[metric.name] = [None] * total
            statuses[metric.name] = ["ok"] * total
            reasons[metric.name] = [""] * total

        coros = []
        for metric, i, sd in tasks:
            coros.append(_score_one(metric, sd, sem, timeout_s, retry_times))
        if not coros:
            return
        # 分批 await，避免一次性 gather 过载（仍由 Semaphore 限流）
        results = await asyncio.gather(*coros)
        # 按序回填
        for (metric, i, sd), score in zip(tasks, results):
            scores_by_metric[metric.name][i] = score
            if score is None:
                statuses[metric.name][i] = "failed"

    asyncio.run(_run_all())

    # 汇总每个指标
    results: List[EvalResult] = []
    for m in metric_names:
        values = scores_by_metric[m]
        if recall_na and m == "context_recall":
            results.append(EvalResult(
                metric=m, values=values, mean=None,
                n_success=0, n_total=total, status="n/a",
                description=_metric_desc(m),
            ))
            continue
        valid = [v for v in values if v is not None]
        if not valid:
            results.append(EvalResult(
                metric=m, values=values, mean=None,
                n_success=0, n_total=total, status="all_failed",
                description=_metric_desc(m),
            ))
        else:
            results.append(EvalResult(
                metric=m, values=values, mean=sum(valid) / len(valid),
                n_success=len(valid), n_total=total, status="ok",
                description=_metric_desc(m),
            ))

    # 逐样本明细
    per_sample = _build_per_sample(samples, metric_names, scores_by_metric, statuses, recall_na)

    summary = {
        "total_samples": total,
        "metric_summary": {r.metric: {"mean": r.mean, "success": r.n_success,
                                      "total": r.n_total, "status": r.status}
                           for r in results},
    }
    return {"results": results, "per_sample": per_sample, "summary": summary}


def _to_sample_dict(sample: EvalSample, idx: int) -> Dict:
    return {
        "user_input": sample.user_input,
        "response": sample.response,
        "retrieved_contexts": sample.retrieved_contexts,
        "reference": sample.reference,
        "_idx": idx,
    }


def _metric_desc(name: str) -> str:
    from eval.metrics import get_metric_description
    return get_metric_description(name)


def _build_per_sample(samples, metric_names, scores, statuses, recall_na) -> List[dict]:
    rows = []
    for i, s in enumerate(samples):
        row = {
            "idx": i,
            "question": s.user_input,
            "intent": s.intent,
            "destination": s.destination,
            "has_reference": bool(s.reference),
            "scores": {},
        }
        for m in metric_names:
            row["scores"][m] = scores[m][i]
        rows.append(row)
    return rows
