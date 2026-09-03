"""
文档切分节点（n04）—— 旅游知识库版

设计规格（与用户共同确认）：
- 计量单位：token（BGE-M3 tokenizer，与嵌入模型一致，见 utils/token_util.py）
- 只有总预算：chunk_size_tokens = 1000，一个切片 = breadcrumb 注入 + 正文，合计 ≤ 1000 token；
  不拆正文/注入预算，正文预算动态计算（注入挤占时正文保底 200 token，见 R4-2）
- 结构化解析：标题切分（1-6 级，跳过代码围栏）+ 表格线性化 + 代码围栏
  （块级公式 $$ 不再做特殊处理，随普通文本递归切分，接受被切断的风险）
- 特殊类型：表格（MarkdownTableLinearizer 线性化，type=table，线性化后每句自带表头语义）
           代码块（整块原子保护，type=code，不切分不合并；≤8000 token 不切允许超预算，>8000 按行硬切）
- 短块合并：body < 300 token 触发，约束 = 同源 path + 同 chunk_type + 非原子 + 合并后 ≤ 1000 token
- 块优化：breadcrumb 注入（简化为 `file_title > 最近一级标题`，不再拼完整层级路径）
- 保底：标题/parent_title/breadcrumb 50 token 截断、无标题块 file_title 兜底、空块过滤（解析/切分/合并后各一次）
- overlap：100 token，取上一块尾部完整句（句边界回溯，不足一句按 token 截尾）
- 元数据：title / file_title / parent_title / part / chunk_type / content（breadcrumb+body）
"""

import json
import os
import re
from typing import Any, Dict, List, Tuple

from agent.import_process.base import BaseNode, setup_logging
from agent.import_process.state import ImportGraphState
from conf.config import get_config
from utils.markdown_util import MarkdownTableLinearizer
from utils.token_util import (
    count_tokens,
    truncate_by_tokens,
    hard_split_by_tokens,
)

# ==================== chunk 类型常量 ====================
CHUNK_TYPE_TEXT = "text"    # 普通文本
CHUNK_TYPE_TABLE = "table"  # 表格线性化文本
CHUNK_TYPE_CODE = "code"    # 代码块（原子保护：不切分、不合并）

# 原子保护类型：切分与合并阶段直接跳过
_ATOMIC_TYPES = {CHUNK_TYPE_CODE}

# 标题识别：1-6 个 # 后跟空格（围栏外的行才会走到这个判断）
_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+)")

# 递归切分分隔符优先级（sep="" 时按 token 硬切兜底）
_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " ", ""]

# 超长代码块保护阈值（token）：≤ 该值不切（允许超 1000 总预算），> 该值按行硬切
_CODE_MAX_TOKENS = 8000

# 正文保底预算（token）：breadcrumb 过长挤占正文时，正文至少保留该值（审阅点 R4-2）
_MIN_BODY_BUDGET = 200

# 句子边界正则（overlap 尾部取完整句用）
_SENTENCE_RE = re.compile(r"[^。！？；\n]+[。！？；\n]?")

# 去标题 # 前缀
_HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s+")


class DocumentSplitNode(BaseNode):
    """文档切分节点：md_content -> chunks（含元数据与类型标记）"""

    name = "document_split_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        config = get_config()

        # 1. 参数校验与获取
        md_content, file_title = self._get_inputs(state)

        # 2. 结构化解析：标题 / 正文 / 表格 / 代码 -> sections
        sections = self._parse_document(md_content, file_title)
        sections = self._filter_empty(sections)

        # 3. 超长块切分（code 原子保护；表格线性化文本按句递归切；overlap 注入）
        sections = self._split_long_sections(sections, config)
        sections = self._filter_empty(sections)

        # 4. 短块合并（同源 + 同类型 + 预算检查）
        sections = self._merge_short_sections(sections, config)
        sections = self._filter_empty(sections)

        # 5. part 编号（同父标题下重新计数）
        sections = self._renumber_parts(sections)

        # 6. 组装最终 chunk（breadcrumb 注入 + 保底）
        chunks = self._assemble_chunks(sections, state, config)

        # 7. 更新 state & 备份 & 日志
        state["chunks"] = chunks
        self._backup_chunks(state, chunks)
        self._log_summary(md_content, chunks, config)

        return state

    # ==================== 参数校验 ====================

    def _get_inputs(self, state: ImportGraphState) -> Tuple[str, str]:
        self.log_step("step1", "切分文档的参数校验以及获取")
        config = get_config()

        md_content = state.get("md_content") or ""
        # 统一换行符
        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

        file_title = state.get("file_title") or ""

        if not md_content.strip():
            raise ValueError(f"[{self.name}] 文档内容为空，无法切分")
        if not file_title:
            raise ValueError(f"[{self.name}] file_title 缺失（应由入口节点写入）")
        if config.chunk_size_tokens <= 0 or config.merge_short_tokens <= 0 \
                or config.chunk_size_tokens <= config.merge_short_tokens:
            raise ValueError(f"[{self.name}] 切片 token 预算参数校验失败")

        return md_content, file_title

    # ==================== 结构化解析 ====================

    def _parse_document(self, md_content: str, file_title: str) -> List[Dict[str, Any]]:
        """逐行扫描，产出 sections 列表。

        状态机规则：
        - 代码围栏（``` / ~~~）：整块收集，type=code（原子保护）
        - HTML 表格（<table> ... </table>）：整块收集后线性化，type=table
        - MD 表格（连续 | 开头行）：整块收集后线性化，type=table
        - 标题（围栏外）：刷新缓冲区，维护 7 级标题层级与路径
        - 其余行（含 $$ 公式，不再特殊处理）：进入当前文本缓冲
        """
        self.log_step("step2", "结构化解析文档（标题/表格/代码）")
        lines = md_content.split("\n")

        sections: List[Dict[str, Any]] = []
        hierarchy: List[str] = [""] * 7  # hierarchy[1..6] = 各级标题
        current_title = ""
        current_path: List[str] = []
        text_buf: List[str] = []

        def _parent_title() -> str:
            # 最近的上级标题；无上级时用文件标题（文档级同源）
            if len(current_path) >= 2:
                return current_path[-2]
            return file_title

        def _section(title: str, body: str, chunk_type: str, **extra) -> Dict[str, Any]:
            return {
                "title": title or file_title,
                "body": body,
                "file_title": file_title,
                "parent_title": _parent_title(),
                "chunk_type": chunk_type,
                "path": list(current_path),
                **extra,
            }

        def _flush_text():
            body = "\n".join(text_buf).strip()
            text_buf.clear()
            if body:
                sections.append(_section(current_title, body, CHUNK_TYPE_TEXT))

        i = 0
        total = len(lines)
        while i < total:
            line = lines[i]
            stripped = line.strip()

            # ---- 1. 代码围栏：整块原子保护 ----
            if stripped.startswith("```") or stripped.startswith("~~~"):
                fence = stripped[:3]
                code_lines = [line]
                i += 1
                while i < total:
                    code_lines.append(lines[i])
                    closed = lines[i].strip().startswith(fence)
                    i += 1
                    if closed:
                        break
                _flush_text()
                sections.append(_section(current_title, "\n".join(code_lines), CHUNK_TYPE_CODE))
                continue

            # ---- 2. HTML 表格：整块收集 + 线性化 ----
            if "<table" in line.lower():
                tbl_lines = [line]
                i += 1
                closed = "</table>" in line.lower()
                while i < total and not closed:
                    tbl_lines.append(lines[i])
                    if "</table>" in lines[i].lower():
                        closed = True
                    i += 1
                _flush_text()
                body = MarkdownTableLinearizer.process("\n".join(tbl_lines)).strip()
                if body:
                    sections.append(_section(current_title, body, CHUNK_TYPE_TABLE))
                continue

            # ---- 3. MD 表格：连续 | 行整块收集 + 线性化 ----
            if stripped.startswith("|"):
                tbl_lines = [line]
                i += 1
                while i < total and lines[i].strip().startswith("|"):
                    tbl_lines.append(lines[i])
                    i += 1
                _flush_text()
                body = MarkdownTableLinearizer.process("\n".join(tbl_lines)).strip()
                if body:
                    sections.append(_section(current_title, body, CHUNK_TYPE_TABLE))
                continue

            # ---- 4. 标题：刷新缓冲区，更新层级（围栏内的 # 已被分支 1 拦截） ----
            match = _HEADING_RE.match(line)
            if match:
                _flush_text()
                level = len(match.group(1))
                current_title = line.strip()
                hierarchy[level] = current_title
                for j in range(level + 1, 7):
                    hierarchy[j] = ""
                current_path = [t for t in hierarchy[1:level + 1] if t]
                i += 1
                continue

            # ---- 5. 普通文本行（含 $$ 公式，随普通文本切分） ----
            text_buf.append(line)
            i += 1

        _flush_text()

        type_stat = {}
        for sec in sections:
            type_stat[sec["chunk_type"]] = type_stat.get(sec["chunk_type"], 0) + 1
        self.logger.info(f"结构化解析完成：{len(sections)} 个 section，类型分布 {type_stat}")
        return sections

    # ==================== 空块过滤 ====================

    def _filter_empty(self, sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """剔除 body 为空/纯空白的 section（解析、切分、合并后各调用一次）。"""
        kept = [sec for sec in sections if sec.get("body") and sec["body"].strip()]
        removed = len(sections) - len(kept)
        if removed:
            self.logger.info(f"过滤空块：剔除 {removed} 个")
        return kept

    # ==================== breadcrumb ====================

    def _build_breadcrumb(self, path: List[str], file_title: str, config) -> str:
        """构建注入行：`file_title > 最近一级标题`（简化，不拼完整层级路径）。

        截断保底：超 title_max_tokens 时先丢 file_title 只留最近一级标题；
        仍超长 → 按 token 截断（头部保留）。
        """
        near = _HEADING_PREFIX_RE.sub("", path[-1]).strip() if path else ""
        if file_title and near:
            bc = f"{file_title} > {near}"
        else:
            bc = near or file_title
        if not bc:
            return ""
        if count_tokens(bc) > config.title_max_tokens and near and file_title:
            bc = near  # 丢 file_title，只留最近一级标题
        if count_tokens(bc) > config.title_max_tokens:
            bc = truncate_by_tokens(bc, config.title_max_tokens)
        return bc

    def _section_body_budget(self, sec: Dict[str, Any], config) -> int:
        """正文预算 = 总预算 - breadcrumb 注入 token；挤占时正文保底 200（R4-2）。"""
        bc = self._build_breadcrumb(sec.get("path") or [], sec.get("file_title") or "", config)
        budget = config.chunk_size_tokens - (count_tokens(bc) + 1 if bc else 0)  # +1 为换行符
        return max(budget, _MIN_BODY_BUDGET)

    # ==================== 超长块切分 ====================

    def _split_long_sections(self, sections: List[Dict[str, Any]], config) -> List[Dict[str, Any]]:
        """超预算的块用 token 递归切分二次切分。

        - code：原子保护（≤8000 token 不切允许超预算；>8000 按行硬切，见 R4-1）
        - text / table：body 超正文预算时按分隔符优先级递归切 + overlap 注入
          （表格线性化后每句自带表头语义，从哪切开都不丢上下文）
        """
        self.log_step("step3", f"超长块切分（总预算 {config.chunk_size_tokens} token，overlap {config.overlap_tokens}）")
        result: List[Dict[str, Any]] = []

        for sec in sections:
            # 原子保护：代码块单独处理
            if sec["chunk_type"] in _ATOMIC_TYPES:
                result.extend(self._split_code_section(sec, config))
                continue

            body = sec["body"]
            body_budget = self._section_body_budget(sec, config)
            if count_tokens(body) <= body_budget:
                result.append(sec)
                continue

            # 正文预算扣除 overlap 预留（重叠部分计入下块预算）
            piece_budget = max(body_budget - config.overlap_tokens, 1)
            pieces = self._recursive_split(body, piece_budget)
            pieces = self._apply_overlap(pieces, config.overlap_tokens)
            if len(pieces) <= 1:
                result.append(sec)
                continue

            for idx, text in enumerate(pieces):
                result.append({
                    **sec,
                    "title": sec["title"],
                    "body": text,
                    "part": idx + 1,
                })
            self.logger.info(
                f"超长块切分：[{sec['title'][:30]}] -> {len(pieces)} 块"
                f"（正文预算 {body_budget} token）"
            )
        return result

    def _split_code_section(self, sec: Dict[str, Any], config) -> List[Dict[str, Any]]:
        """代码块原子保护（审阅点 R4-1）：
        - ≤ chunk_size_tokens：正常
        - ≤ 8000 token：不切，允许超预算（BGE-M3 上限 8192），告警
        - > 8000 token：按行边界硬切成多个 code chunk（贴近预算，不带 overlap），防炸嵌入模型
        """
        body = sec["body"]
        tokens = count_tokens(body)
        if tokens <= config.chunk_size_tokens:
            return [sec]
        if tokens <= _CODE_MAX_TOKENS:
            self.logger.warning(
                f"代码块 {tokens} token 超出块预算 {config.chunk_size_tokens}，"
                f"原子保护不切（≤{_CODE_MAX_TOKENS} 允许超预算）: {sec['title'][:30]}"
            )
            return [sec]

        # 按行硬切：逐行装箱至贴近预算
        body_budget = self._section_body_budget(sec, config)
        lines = body.split("\n")
        pieces: List[str] = []
        cur: List[str] = []
        cur_len = 0
        for ln in lines:
            ln_len = count_tokens(ln + "\n")
            if cur and cur_len + ln_len > body_budget:
                pieces.append("\n".join(cur))
                cur, cur_len = [], 0
            cur.append(ln)
            cur_len += ln_len
        if cur:
            pieces.append("\n".join(cur))

        # 单行超预算的极端情况：对该 piece 按 token 硬切兜底
        final: List[str] = []
        for p in pieces:
            if count_tokens(p) <= body_budget:
                final.append(p)
            else:
                final.extend(hard_split_by_tokens(p, body_budget))

        result = []
        for idx, text in enumerate(final):
            result.append({**sec, "body": text, "part": idx + 1})
        self.logger.warning(
            f"超大代码块 {tokens} token，按行硬切为 {len(result)} 块: {sec['title'][:30]}"
        )
        return result

    # ==================== token 递归切分 ====================

    def _recursive_split(self, text: str, budget: int, sep_idx: int = 0) -> List[str]:
        """token 口径的递归切分。

        1. 整体 ≤ budget → 原样返回
        2. 按分隔符优先级找第一个存在者，split（分隔符保留在碎片尾部）
        3. 贪心装箱合并相邻碎片至 ≤ budget
        4. 单个碎片仍超 budget → 用下一级分隔符递归
        5. 所有分隔符都不存在 / sep="" → 按 token 硬切兜底
        """
        if count_tokens(text) <= budget:
            return [text]

        while sep_idx < len(_SEPARATORS):
            sep = _SEPARATORS[sep_idx]
            if sep == "":
                return [p for p in hard_split_by_tokens(text, budget) if p]
            if sep not in text:
                sep_idx += 1
                continue

            # split 并把分隔符保留在碎片尾部，避免句子粘连
            raw_parts = text.split(sep)
            fragments = []
            for idx, part in enumerate(raw_parts):
                if idx < len(raw_parts) - 1:
                    fragments.append(part + sep)
                else:
                    fragments.append(part)

            # 贪心装箱（碎片 token 数求和近似，误差由下方递归复核兜底）
            pieces: List[str] = []
            cur = ""
            cur_len = 0
            for frag in fragments:
                if not frag:
                    continue
                frag_len = count_tokens(frag)
                if not cur:
                    cur, cur_len = frag, frag_len
                elif cur_len + frag_len <= budget:
                    cur += frag
                    cur_len += frag_len
                else:
                    pieces.append(cur)
                    cur, cur_len = frag, frag_len
            if cur:
                pieces.append(cur)

            # 单个 piece 仍超预算 → 下一级分隔符递归
            final: List[str] = []
            for p in pieces:
                if count_tokens(p) <= budget:
                    final.append(p)
                else:
                    final.extend(self._recursive_split(p, budget, sep_idx + 1))
            return final

        return [p for p in hard_split_by_tokens(text, budget) if p]

    def _apply_overlap(self, pieces: List[str], overlap_tokens: int) -> List[str]:
        """为同一切分产生的相邻块注入重叠：第 i 块（i≥2）头部前置第 i-1 块尾部
        ≤ overlap_tokens 的完整句（句边界回溯；不足一句按 token 截尾）。"""
        if len(pieces) < 2 or overlap_tokens <= 0:
            return pieces

        result = [pieces[0]]
        for i in range(1, len(pieces)):
            tail = self._extract_tail_overlap(pieces[i - 1], overlap_tokens)
            result.append(f"{tail}\n{pieces[i]}" if tail else pieces[i])
        return result

    @staticmethod
    def _extract_tail_overlap(text: str, max_tokens: int) -> str:
        """从文本尾部取 ≤ max_tokens 的完整句（按 。！？；\\n 边界回溯收集）。

        连一个完整句都装不下时，从尾部按 token 截取。
        """
        sentences = [m.group(0) for m in _SENTENCE_RE.finditer(text) if m.group(0).strip()]
        collected: List[str] = []
        total = 0
        for s in reversed(sentences):
            s_len = count_tokens(s)
            if total + s_len > max_tokens:
                break
            collected.insert(0, s)
            total += s_len
        if collected:
            return "".join(collected).strip()
        return truncate_by_tokens(text, max_tokens)

    # ==================== 短块合并 ====================

    def _merge_short_sections(self, sections: List[Dict[str, Any]], config) -> List[Dict[str, Any]]:
        """短块合并：带预算检查的顺序合并。

        合并条件（全部满足才合并）：
        1. 触发：当前块 body token < merge_short_tokens（300）
        2. 同源：完整标题路径 path 相同（同一章节内的兄弟块，绝不跨章节合并）
        3. 同类型：chunk_type 相同（text 与 text、table 与 table）
        4. 非原子：code 类型永不合并
        5. 预算：合并后 body ≤ chunk_size_tokens，否则当前块封箱、下一块开新箱
        """
        self.log_step("step4", f"短块合并（阈值 {config.merge_short_tokens}，上限 {config.chunk_size_tokens}）")
        if not sections:
            return []

        result: List[Dict[str, Any]] = []
        current = dict(sections[0])
        merged_count = 0

        for nxt in sections[1:]:
            nxt = dict(nxt)
            triggered = count_tokens(current.get("body") or "") < config.merge_short_tokens
            same_section = current.get("path") == nxt.get("path")
            same_type = current.get("chunk_type") == nxt.get("chunk_type")
            both_mergeable = (current.get("chunk_type") not in _ATOMIC_TYPES
                              and nxt.get("chunk_type") not in _ATOMIC_TYPES)

            if triggered and same_section and same_type and both_mergeable:
                merged_body = current["body"].rstrip() + "\n\n" + nxt["body"].lstrip()
                # 预算检查：合并后不超上限才吸收，否则当前块封箱
                if count_tokens(merged_body) <= config.chunk_size_tokens:
                    current["body"] = merged_body
                    # 合并块用所在章节标题概括（同源聚合），并清理切片序号（后面统一重编）
                    path = current.get("path") or []
                    current["title"] = path[-1] if path else current.get("title")
                    current.pop("part", None)
                    merged_count += 1
                    continue

            result.append(current)
            current = nxt

        result.append(current)
        if merged_count:
            self.logger.info(f"短块合并：吸收了 {merged_count} 个块")
        return result

    # ==================== part 编号 ====================

    def _renumber_parts(self, sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """同一章节（相同标题路径）下的块顺序编号（part 从 1 开始）。"""
        counter: Dict[tuple, int] = {}
        for sec in sections:
            key = tuple(sec.get("path") or [])
            counter[key] = counter.get(key, 0) + 1
            sec["part"] = counter[key]
        return sections

    # ==================== 组装最终 chunk ====================

    def _assemble_chunks(self, sections: List[Dict[str, Any]],
                         state: ImportGraphState, config) -> List[Dict[str, Any]]:
        """组装 chunk：
        - breadcrumb 注入（简化为 `file_title > 最近一级标题`，50 token 截断）
        - content = breadcrumb + 换行 + body
        - 保底：标题/parent_title 50 token 截断、无标题 file_title 兜底
        """
        self.log_step("step5", "组装最终 chunk（breadcrumb 注入 + 元数据回填）")
        file_title = state.get("file_title") or ""

        chunks: List[Dict[str, Any]] = []
        for sec in sections:
            # ---- 保底：标题截断 + 兜底 ----
            title = (sec.get("title") or file_title or "无标题").strip()
            title = _HEADING_PREFIX_RE.sub("", title).strip() or "无标题"
            if count_tokens(title) > config.title_max_tokens:
                self.logger.warning(f"标题过长截断：{title[:30]}...")
                title = truncate_by_tokens(title, config.title_max_tokens)

            # ---- parent_title：50 token 截断 ----
            parent_title = (sec.get("parent_title") or "").strip()
            parent_title = _HEADING_PREFIX_RE.sub("", parent_title).strip()
            if count_tokens(parent_title) > config.title_max_tokens:
                parent_title = truncate_by_tokens(parent_title, config.title_max_tokens)

            # ---- breadcrumb：file_title > 最近一级标题 ----
            breadcrumb = self._build_breadcrumb(sec.get("path") or [], file_title, config)

            body = sec["body"].strip()
            content = f"{breadcrumb}\n{body}" if breadcrumb else body

            chunk = {
                "title": title,
                "file_title": file_title,
                "parent_title": parent_title,
                "part": sec.get("part", 1),
                "chunk_type": sec.get("chunk_type", CHUNK_TYPE_TEXT),
                "content": content,
            }
            chunks.append(chunk)
        return chunks

    # ==================== 日志 & 备份 ====================

    def _log_summary(self, raw_content: str, chunks: List[dict], config):
        """输出切分统计信息"""
        self.log_step("step6", "输出统计")

        lines_count = raw_content.count("\n") + 1
        self.logger.info(f"原文档行数: {lines_count}")
        self.logger.info(
            f"最终切分块数: {len(chunks)}（总预算 {config.chunk_size_tokens} token，合并阈值 {config.merge_short_tokens}）"
        )

        if chunks:
            lengths = [count_tokens(c["content"]) for c in chunks]
            type_stat = {}
            for c in chunks:
                type_stat[c.get("chunk_type", CHUNK_TYPE_TEXT)] = type_stat.get(c.get("chunk_type", CHUNK_TYPE_TEXT), 0) + 1
            self.logger.info(
                f"content token 数：min={min(lengths)} / max={max(lengths)} / avg={sum(lengths) // len(lengths)}，类型分布 {type_stat}"
            )
            self.logger.info("块预览:")
            for i, c in enumerate(chunks[:5]):
                self.logger.info(f"  {i + 1}. [{c.get('chunk_type')}] {c.get('title', '')[:30]}...")
            if len(chunks) > 5:
                self.logger.info(f"  ... 还有 {len(chunks) - 5} 个块")

    def _backup_chunks(self, state: ImportGraphState, chunks: List[dict]):
        """将切分结果备份到 JSON 文件（调试用）"""
        self.log_step("step7", "备份切片")

        local_dir = state.get("file_dir", "")
        if not local_dir:
            self.logger.debug("未设置 file_dir，跳过备份")
            return

        try:
            os.makedirs(local_dir, exist_ok=True)
            output_path = os.path.join(local_dir, "chunks.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=2)
            self.logger.info(f"已备份到: {output_path}")
        except Exception as e:
            self.logger.warning(f"备份失败: {e}")


############ 测试 ###############
if __name__ == "__main__":
    setup_logging()

    # 内置旅游攻略样例：覆盖标题层级 / MD表格 / HTML表格 / 代码原子 / 公式随普通文本 / 短节 / 超长节 / 空块
    sample_md = """# 北京三日游攻略

北京是中国的首都，拥有三千余年建城历史。

## Day 1 故宫

故宫门票价格如下：

| 项目 | 价格 | 开放时间 |
|------|------|----------|
| 旺季门票 | 60元 | 8:30-17:00 |
| 淡季门票 | 40元 | 8:30-16:30 |
| 珍宝馆 | 10元 | 8:30-17:00 |

游览路线建议从午门进入，沿中轴线参观。

$$E = mc^2$$

这是一个很短的注意事项。

## Day 2 长城

短内容一。

短内容二。

### 交通方式

<table><tr><th>方式</th><th>耗时</th><th>费用</th></tr><tr><td>公交877</td><td>90分钟</td><td>12元</td></tr><tr><td>S2线</td><td>70分钟</td><td>6元</td></tr></table>

```python
def book_ticket(date, count):
    return f"已预订 {date} 的 {count} 张门票"
```

### 超长段落测试

""" + "八达岭长城是明长城中保存最好的一段，也是最具代表性的一段。 " * 40 + """

## Day 3 颐和园

颐和园是中国现存规模最大的皇家园林。
"""

    document_node = DocumentSplitNode()
    state = {
        "file_title": "北京三日游攻略",
        "md_content": sample_md,
        "file_dir": r"./temp-files",
    }
    result = document_node.process(state)

    print(f"\n最终 chunk 数量: {len(result['chunks'])}")
    for i, c in enumerate(result["chunks"]):
        print(f"--- chunk {i + 1} [type={c['chunk_type']}] part={c['part']} "
              f"content_tokens={count_tokens(c['content'])} ---")
        print(f"    title: {c['title']}")
        print(f"    content 预览: {c['content'][:80].replace(chr(10), ' / ')}...")
