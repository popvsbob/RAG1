"""报告渲染：控制台表格 / Markdown / JSON / CSV 四件套。

纯 Python 字符串格式化，不引入 pandas（pandas 在 ragas 的 all extra 里，不在默认依赖）。
"""

import csv
import json
import os
import time
from typing import Dict, List

from eval.models import EvalResult


def _fmt(v) -> str:
    """分数格式化：None → 'n/a'，数值 → 保留 3 位。"""
    if v is None:
        return "n/a"
    return f"{v:.3f}"


def render_console(results: List[EvalResult], per_sample: List[dict],
                   dataset_name: str, judge_label: str, embed_label: str,
                   elapsed_s: float, include_web: bool) -> str:
    """控制台汇总表 + 逐样本表。"""
    lines = []
    total = results[0].n_total if results else 0
    success = max(r.n_success for r in results) if results else 0
    lines.append("=" * 62)
    lines.append("评估摘要")
    lines.append(f"  数据集: {dataset_name}  样本: {total}  耗时: {elapsed_s:.1f}s")
    lines.append(f"  judge: {judge_label}   embedding: {embed_label}   web上下文: {'开' if include_web else '关'}")
    lines.append("=" * 62)
    lines.append(f"{'指标':<20}{'均值':>8}{'成功/总数':>12}  说明")
    lines.append("-" * 62)
    for r in results:
        mean = "n/a" if r.mean is None else f"{r.mean:.3f}"
        lines.append(f"{r.metric:<20}{mean:>8}{f'{r.n_success}/{r.n_total}':>12}  {r.description}")
    lines.append("")
    lines.append("逐样本明细：")
    lines.append(f"{'#':<4}{'问题(截断)':<24}{'intent':<10}{'score':<16}status")
    lines.append("-" * 62)
    for row in per_sample:
        q = row["question"][:22] + ("..." if len(row["question"]) > 22 else "")
        score_str = ",".join(f"{m}:{_fmt(row['scores'][m])}" for m in row["scores"])
        has_ref = "✓" if row["has_reference"] else "✗"
        lines.append(f"{row['idx']:<4}{q:<24}{str(row['intent'] or ''):<10}{score_str:<16}ref={has_ref}")
    return "\n".join(lines)


def render_markdown(results: List[EvalResult], per_sample: List[dict],
                    dataset_name: str, judge_label: str, embed_label: str,
                    elapsed_s: float, include_web: bool) -> str:
    """Markdown 报告。"""
    lines = ["# RAGAS 评估报告", ""]
    total = results[0].n_total if results else 0
    lines.append(f"- 数据集：`{dataset_name}`　样本数：{total}　耗时：{elapsed_s:.1f}s")
    lines.append(f"- judge：`{judge_label}`　embedding：`{embed_label}`　web 上下文：{'开' if include_web else '关'}")
    lines.append("")

    lines.append("## 指标汇总")
    lines.append("")
    lines.append("| 指标 | 均值 | 成功/总数 | 状态 | 说明 |")
    lines.append("|---|---|---|---|---|")
    for r in results:
        mean = "n/a" if r.mean is None else f"{r.mean:.3f}"
        lines.append(f"| {r.metric} | {mean} | {r.n_success}/{r.n_total} | {r.status} | {r.description} |")
    lines.append("")

    lines.append("## 逐样本")
    lines.append("")
    metric_names = list(results[0].values) if results and len(results) == 1 else [r.metric for r in results]
    header = "| # | 问题 | " + " | ".join(metric_names) + " | 参考 |"
    lines.append(header)
    lines.append("|---|" + "---|" * (len(metric_names) + 2))
    for row in per_sample:
        q = row["question"]
        cells = [f"`{_fmt(row['scores'][m])}`" for m in metric_names]
        ref = "有" if row["has_reference"] else "无"
        lines.append(f"| {row['idx']} | {q} | " + " | ".join(cells) + f" | {ref} |")
    lines.append("")

    # Top-N 最差样本
    lines.append("## 最差样本（按各指标均值排序）")
    lines.append("")
    worst = _top_worst(per_sample, metric_names, top_n=5)
    if worst:
        for w in worst:
            lines.append(f"- **#{w['idx']}** {w['question'][:60]}")
            lines.append(f"  - " + "; ".join(f"{m}={_fmt(w['scores'][m])}" for m in metric_names))
    else:
        lines.append("无")
    lines.append("")
    lines.append("---")
    lines.append(f"*生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}*")
    return "\n".join(lines)


def _top_worst(per_sample: List[dict], metric_names: List[str], top_n: int = 5) -> List[dict]:
    """按可用分数均值升序取最差样本。"""
    scored = []
    for row in per_sample:
        vals = [row["scores"].get(m) for m in metric_names]
        valid = [v for v in vals if v is not None]
        if not valid:
            continue
        avg = sum(valid) / len(valid)
        scored.append((avg, row))
    scored.sort(key=lambda x: x[0])
    return [r for _, r in scored[:top_n]]


def write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, EvalResult):
        return {"metric": o.metric, "mean": o.mean, "n_success": o.n_success,
                "n_total": o.n_total, "status": o.status, "description": o.description}
    return str(o)


def write_csv(path: str, per_sample: List[dict], metric_names: List[str]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["idx", "question", "intent", "destination", "has_reference"] + metric_names)
        for row in per_sample:
            writer.writerow([
                row["idx"], row["question"], row["intent"] or "", row["destination"] or "",
                "Y" if row["has_reference"] else "N",
            ] + ["" if row["scores"][m] is None else f"{row['scores'][m]:.3f}" for m in metric_names])


def save_report(out_dir: str, dataset_name: str, results: List[EvalResult],
                per_sample: List[dict], judge_label: str, embed_label: str,
                elapsed_s: float, include_web: bool, config_snapshot: dict) -> Dict[str, str]:
    """渲染并落盘四件套，返回产物路径映射。"""
    os.makedirs(out_dir, exist_ok=True)
    metric_names = [r.metric for r in results]

    report_md = render_markdown(results, per_sample, dataset_name, judge_label,
                                embed_label, elapsed_s, include_web)
    console = render_console(results, per_sample, dataset_name, judge_label,
                             embed_label, elapsed_s, include_web)

    md_path = os.path.join(out_dir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    json_path = os.path.join(out_dir, "scores.json")
    write_json(json_path, {
        "summary": {r.metric: {"mean": r.mean, "n_success": r.n_success,
                               "n_total": r.n_total, "status": r.status} for r in results},
        "per_sample": per_sample,
        "config": config_snapshot,
        "elapsed_s": elapsed_s,
        "dataset": dataset_name,
        "judge": judge_label,
        "embedding": embed_label,
        "include_web": include_web,
    })

    csv_path = os.path.join(out_dir, "per_sample.csv")
    write_csv(csv_path, per_sample, metric_names)

    return {"console": console, "report.md": md_path, "scores.json": json_path,
            "per_sample.csv": csv_path}
