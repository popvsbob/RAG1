"""上下文抽取：从 state 反解析"实际进 prompt 的本地上下文"。

忠实度等指标要求 retrieved_contexts 是真正喂给生成模型的文本，
否则会被系统性低估。抽取策略（三级降级）：
1. 解析 state["prompt"]：按行首 [n] 来源：知识库 切块，取块体正文（最忠实，含截断后的真实集合）
2. 失败 → 退回 state["reranked_docs"] 的 content 列表
3. 仍为空 → 标记 no_context（忠实度/上下文类指标跳过，避免 0 分污染均值）

web 内容处理：默认 include_web=False，只把本地切片计入 retrieved_contexts。
原因：联网结果不是知识库检索产物，计入会把"正确引用联网信息"误判为幻觉。
"""

import logging
import re
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# 本地块行首： [1] 来源：知识库 | 标签
_LOCAL_BLOCK_RE = re.compile(r"^\[\d+\]\s*来源：知识库")
# web 块行首： [n] 来源：联网搜索 | ...
_WEB_BLOCK_RE = re.compile(r"^\[\d+\]\s*来源：联网搜索")


def extract_local_contexts(state: Dict[str, Any], include_web: bool = False) -> List[str]:
    """从 state 抽取实际进 prompt 的上下文（本地切片；web 默认排除）。

    Args:
        state: 查询图返回的完整 state。
        include_web: 是否把联网块也计入（默认 False）。

    Returns:
        上下文文本列表；无法提取时返回空列表。
    """
    prompt = (state.get("prompt") or "").strip()
    if prompt:
        contexts = _parse_prompt(prompt, include_web=include_web)
        if contexts:
            return contexts

    # 降级 2：退回 reranked_docs.content
    docs = state.get("reranked_docs") or []
    contents = [str(d.get("content") or "").strip() for d in docs
                if isinstance(d, dict) and (d.get("content") or "").strip()]
    if contents:
        return contents

    # 降级 3：仍为空
    return []


def _parse_prompt(prompt: str, include_web: bool) -> List[str]:
    """解析 prompt，按行首 [n] 来源 切块，返回各块正文。

    - 默认只保留"来源：知识库"的本地块
    - include_web=True 时同时保留"来源：联网搜索"的块
    """
    contexts: List[str] = []
    current_lines: List[str] = []
    current_kind: str | None = None

    def flush():
        nonlocal current_lines, current_kind
        if current_kind == "local":
            body = "\n".join(current_lines).strip()
            if body:
                contexts.append(body)
        elif include_web and current_kind == "web":
            body = "\n".join(current_lines).strip()
            if body:
                contexts.append(body)
        current_lines = []
        current_kind = None

    for line in prompt.splitlines():
        stripped = line.strip()
        if _LOCAL_BLOCK_RE.match(stripped):
            flush()
            current_kind = "local"
            # 跳过标签行（[n] 来源：... ），从正文开始
            current_lines = []
        elif _WEB_BLOCK_RE.match(stripped):
            flush()
            current_kind = "web"
            current_lines = []
        else:
            if current_kind is not None:
                current_lines.append(line)
    flush()
    return contexts
