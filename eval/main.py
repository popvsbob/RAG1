"""评估 CLI 入口。

用法：
  # offline：只评估（需已有 samples.jsonl 或含 answer/contexts 的数据集）
  python -m eval.main --dataset eval/datasets/your_dataset.jsonl --mode offline

  # online：跑真实检索链路再评估
  python -m eval.main --dataset eval/datasets/your_dataset.jsonl --mode online --limit 10

  # 只跑部分指标 / 切换裁判
  python -m eval.main --mode offline --metrics faithfulness,context_recall \
      --judge-provider local --judge-model qwen3.5-9B

  # 干跑：只校验数据集与组件可用性，不调 LLM
  python -m eval.main --mode offline --dry-run
"""

import argparse
import json
import logging
import os
import time
from typing import Dict, List

from eval.config_eval import get_eval_config
from eval.dataset_loader import load_test_samples, load_offline_samples

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="RAGAS 评估 CLI")
    p.add_argument("--dataset", default=None, help="测试集/离线样本路径（默认读配置）")
    p.add_argument("--mode", choices=["online", "offline"], default="offline",
                   help="online=跑真实检索链路再评估；offline=只评估已有样本")
    p.add_argument("--limit", type=int, default=0, help="采样条数上限（0=全部）")
    p.add_argument("--metrics", default=None, help="逗号分隔指标名（默认全开）")
    p.add_argument("--judge-provider", choices=["cloud", "local"], default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--embedding-provider", choices=["bge_m3", "cloud"], default=None)
    p.add_argument("--concurrency", type=int, default=None)
    p.add_argument("--include-web", action="store_true", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--dry-run", action="store_true", help="只校验数据集与组件，不调 LLM")
    return p.parse_args()


def _apply_overrides(args, cfg):
    """把 CLI 参数覆盖到配置对象。"""
    if args.dataset:
        cfg.dataset_path = args.dataset
    if args.metrics:
        cfg.metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    if args.judge_provider:
        cfg.judge_provider = args.judge_provider
    if args.judge_model:
        cfg.judge_model = args.judge_model
    if args.embedding_provider:
        cfg.embedding_provider = args.embedding_provider
    if args.concurrency:
        cfg.concurrency = args.concurrency
    if args.include_web is not None:
        cfg.include_web = args.include_web
    if args.output_dir:
        cfg.report_dir = args.output_dir


def _load_samples(cfg, args):
    """按模式加载样本：online 采集 / offline 读取。"""
    from eval.models import EvalSample
    from eval import runner

    if args.mode == "online":
        test_samples = load_test_samples(cfg.dataset_path)
        if not test_samples:
            logger.warning("测试集为空，无法 online 采集")
            return []
        collected = runner.run_online(
            test_samples, limit=args.limit,
            persist_history=cfg.persist_history,
            include_web=cfg.include_web,
        )
        # 落盘 samples.jsonl（供 offline 复用）
        run_dir = os.path.join(cfg.report_dir, time.strftime("%Y%m%d-%H%M%S"))
        samples_path = os.path.join(run_dir, "samples.jsonl")
        runner.save_samples(collected, samples_path)
        return collected
    else:  # offline
        return load_offline_samples(cfg.dataset_path)


def _build_judge_labels(cfg) -> tuple:
    """返回 (judge_label, embed_label)。"""
    judge = f"{cfg.judge_provider}:{cfg.judge_model}"
    embed = cfg.embedding_provider
    return judge, embed


def main():
    args = parse_args()
    cfg = get_eval_config()
    _apply_overrides(args, cfg)

    # ---- dry-run：只校验数据与组件 ----
    if args.dry_run:
        _dry_run(cfg)
        return

    # ---- 加载/采集样本 ----
    t0 = time.time()
    samples = _load_samples(cfg, args)
    if not samples:
        logger.error("无可用评估样本，退出")
        return

    # ---- 初始化 judge 与指标 ----
    from eval.judge import get_judge_llm, get_judge_embeddings
    from eval.metrics import build_metric_handles
    from eval import evaluator
    from eval import report as report_mod

    llm = get_judge_llm()
    embeddings = get_judge_embeddings()
    handles = build_metric_handles(cfg.metrics, llm=llm, embeddings=embeddings)
    if not handles:
        logger.error("没有可用指标（检查 --metrics），退出")
        return

    # ---- 执行评估 ----
    out = evaluator.evaluate(samples, handles, concurrency=cfg.concurrency,
                             timeout_s=cfg.timeout_s, retry_times=cfg.retry_times)
    elapsed = time.time() - t0

    # ---- 报告 ----
    judge_label, embed_label = _build_judge_labels(cfg)
    run_dir = os.path.join(cfg.report_dir, time.strftime("%Y%m%d-%H%M%S"))
    config_snapshot = _config_snapshot(cfg)
    paths = report_mod.save_report(
        run_dir, os.path.basename(cfg.dataset_path), out["results"], out["per_sample"],
        judge_label, embed_label, elapsed, cfg.include_web, config_snapshot,
    )

    print(paths["console"])
    print("\n产物已保存至:")
    for k, v in paths.items():
        if k != "console":
            print(f"  {k}: {v}")


def _dry_run(cfg):
    """干跑：校验数据集结构与组件可用性，不调 LLM/embedding 实际打分。"""
    print("== dry-run 校验 ==")
    test_samples = load_test_samples(cfg.dataset_path)
    print(f"数据集字段校验: {len(test_samples)} 条有效（file={os.path.basename(cfg.dataset_path)}）")
    ref_count = sum(1 for s in test_samples if s.reference)
    print(f"含 reference: {ref_count}/{len(test_samples)}")
    if ref_count / max(len(test_samples), 1) < 0.5:
        print("  提示: reference 覆盖率 < 50%，context_recall 将不可靠")
    # 指标可用性
    from eval.metrics import list_supported_metrics
    print(f"启用指标: {cfg.metrics}")
    print(f"支持指标: {list_supported_metrics()}")
    # 组件
    try:
        from eval.judge import get_judge_llm, get_judge_embeddings
        llm = get_judge_llm()
        emb = get_judge_embeddings()
        print(f"judge 组件可实例化: {type(llm).__name__}")
        print(f"embedding 组件可实例化: {type(emb).__name__}")
        print("dry-run 通过 ✅（未调用任何 LLM/embedding 打分）")
    except Exception as e:  # noqa: BLE001
        print(f"dry-run 组件校验失败: {e}")


def _config_snapshot(cfg) -> dict:
    return {
        "judge_provider": cfg.judge_provider,
        "judge_model": cfg.judge_model,
        "embedding_provider": cfg.embedding_provider,
        "concurrency": cfg.concurrency,
        "timeout_s": cfg.timeout_s,
        "retry_times": cfg.retry_times,
        "include_web": cfg.include_web,
        "persist_history": cfg.persist_history,
        "metrics": cfg.metrics,
    }


if __name__ == "__main__":
    main()
