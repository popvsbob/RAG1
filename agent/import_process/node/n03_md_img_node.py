"""
md 文件图片解析节点（n03）—— 旅游知识库版

设计规格（与用户共同确认）：
- 扫描方向：以 md 中的图片引用为主键遍历（不再遍历图片目录反查），
  天然覆盖"引用存在但文件缺失"场景；目录中未被引用的图片自然跳过
- 上下文：最近标题 + 图片引用前后各 ≤100 token（BGE-M3 tokenizer 计量）
- VLM 摘要：串行阻塞调用（无并发），失败指数退避重试 3 次（2s/4s/8s）
- 限流：保留固定速率限流（requests_per_minute）
- 图片处理：
  · 成功 → 上传 MinIO，md 引用替换为 ![摘要](远程URL)
  · VLM 失败 → 整个引用替换为纯文本占位 [图片：摘要生成失败]，不上传 MinIO
  · 图片文件缺失 → 整个引用替换为 [图片缺失] + 日志标记（文件名+路径），后续单独处理
- 保底：
  · MinIO 连接失败 / 单张上传重试后仍失败 → 报错中断（避免引用悬挂）
  · 目录中存在未被引用的图片 → 跳过（不动、不删）
  · 无图片引用 → warning，md_content 原样传递
"""

import base64
import logging
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import List, Optional, Tuple

from openai import OpenAI

from agent.import_process.base import BaseNode, setup_logging
from agent.import_process.state import ImportGraphState
from conf.config import get_config
from utils.minio_util import get_minio_client
from utils.token_util import count_tokens, truncate_by_tokens

# 图片引用正则：![alt](url)
_IMG_REF_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
# 远程 URL（已替换过/外链，跳过）
_REMOTE_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
# 标题行
_HEADING_RE = re.compile(r"^#{1,6}\s+")
# 其它图片引用形成的独立段落（上下文收集时跳过）
_IMG_LINE_RE = re.compile(r"^!\[.*?\]\(.*?\)$")

# 占位文本
_PLACEHOLDER_IMG_MISSING = "[图片缺失]"
_PLACEHOLDER_VLM_FAILED = "[图片：摘要生成失败]"


class MarkDownImageNode(BaseNode):
    """md 图片解析节点：提取引用 → VLM 摘要 → MinIO 上传 → 替换引用"""

    name = "md_img_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        config = get_config()

        # 1. 读取 md 内容
        md_content, md_path_obj = self._get_md(state)
        md_dir = md_path_obj.parent

        # 2. 以 md 引用为主键扫描（跨行内容中的引用由 findall 全文捕获）
        refs = _IMG_REF_RE.findall(md_content)
        if not refs:
            self.logger.warning(f"文件{md_path_obj.name}无图片引用，跳过图片处理")
            state["md_content"] = md_content
            return state
        self.logger.info(f"扫描到 {len(refs)} 个图片引用")

        # 3. 统计目录中未被引用的图片（记日志，不动不删）
        self._log_unreferenced_images(md_dir, refs, config)

        # 4. 构建 VLM 客户端（确定性配置失败直接报错，避免整篇静默降级）
        client = self._build_vlm_client(config)

        # 5. 构建 MinIO 客户端（连接失败直接报错，不再走 mock url）
        minio_client = get_minio_client()
        if minio_client is None:
            raise RuntimeError(f"[{self.name}] MinIO 客户端创建失败，图片处理中断")

        # 6. 串行处理每个引用：缺失占位 → VLM 摘要 → MinIO 上传 → 替换
        new_md_content = md_content
        replaced = 0
        for alt, url in refs:
            full_ref = f"![{alt}]({url})"

            # 6.1 已是远程 URL（外链/历史替换）→ 跳过
            if _REMOTE_URL_RE.match(url.strip()):
                continue

            # 6.2 图片文件缺失 → 替换 [图片缺失] + 日志标记（后续单独处理）
            img_path = (md_dir / url.strip()).resolve()
            if not img_path.exists():
                new_md_content = new_md_content.replace(full_ref, _PLACEHOLDER_IMG_MISSING)
                self.logger.warning(
                    f"图片缺失: file={md_path_obj.name}, path={url}（引用已替换为 {_PLACEHOLDER_IMG_MISSING}）"
                )
                continue

            # 6.3 上下文：最近标题 + 前后各 ≤100 token
            context = self._find_img_context(md_content, url, config)

            # 6.4 固定速率限流（串行阻塞调用）
            self._enforce_rate_limit(self._timestamps, config.requests_per_minute, 60)

            # 6.5 VLM 摘要（串行，退避重试 3 次）
            summary = self._get_img_summary(config, client, md_path_obj.stem, str(img_path), context)
            if not summary:
                # VLM 失败 → 整个引用替换为占位，不上传 MinIO
                new_md_content = new_md_content.replace(full_ref, _PLACEHOLDER_VLM_FAILED)
                self.logger.warning(
                    f"VLM 摘要生成失败（已重试），替换占位: file={md_path_obj.name}, path={url}"
                )
                continue

            # 6.6 MinIO 上传（单张失败退避重试，仍失败报错中断）
            remote_url = self._upload_to_minio(minio_client, config, img_path, md_path_obj.stem)

            # 6.7 替换引用：![摘要](远程URL)
            new_md_content = new_md_content.replace(full_ref, f"![{summary}]({remote_url})")
            replaced += 1

        # 7. 备份新 md（调试）
        self._backup_new_md_file(md_path_obj, new_md_content)

        # 8. 更新 state
        self.logger.info(f"图片处理完成：替换 {replaced}/{len(refs)} 个引用")
        state["md_content"] = new_md_content
        return state

    def __init__(self, config=None):
        super().__init__(config)
        self._timestamps: deque = deque()  # 限流时间戳队列

    # ==================== md 读取 ====================

    def _get_md(self, state: ImportGraphState) -> Tuple[str, Path]:
        """读取 md 内容与路径。"""
        self.log_step("step1", "读取md内容")
        md_path = state.get("md_path", "")
        if not md_path:
            raise ValueError("md文件不存在", self.name)

        md_path_obj = Path(md_path)
        if not md_path_obj.exists():
            raise ValueError("md文件路径无效", self.name)

        with open(md_path_obj, "r", encoding="utf-8") as f:
            md_content = f.read()

        return md_content, md_path_obj

    # ==================== 未引用图片统计 ====================

    def _log_unreferenced_images(self, md_dir: Path, refs: List[Tuple[str, str]], config):
        """目录中存在但 md 未引用的图片：记 debug 日志计数，跳过（不动、不删）。"""
        image_dir = md_dir / "images"
        if not image_dir.exists():
            return
        referenced_names = {Path(url.strip()).name for _, url in refs}
        untracked = [
            name for name in os.listdir(image_dir)
            if os.path.splitext(name)[1] in config.image_extensions
            and name not in referenced_names
        ]
        if untracked:
            self.logger.debug(
                f"images 目录中存在 {len(untracked)} 个未被引用的图片，跳过处理: {untracked[:5]}"
            )

    # ==================== 图片上下文 ====================

    def _find_img_context(self, md_content: str, url: str, config) -> Tuple[str, str, str]:
        """提取图片引用的上下文：(最近标题, 上文 ≤100 token, 下文 ≤100 token)。

        以上文标题为界收集段落（跳过其它图片引用行），按 token 计量从近到远收集。
        """
        max_tokens = config.img_context_tokens
        pattern = re.compile(r"!\[[^\]]*\]\(" + re.escape(url.strip()) + r"\)")
        md_lines = md_content.split("\n")

        for line_idx, line in enumerate(md_lines):
            if not pattern.search(line):
                continue

            # 1. 向上找最近标题（含索引）
            head_title = ""
            head_index = -1
            for i in range(line_idx - 1, -1, -1):
                if _HEADING_RE.match(md_lines[i]):
                    head_title = md_lines[i]
                    head_index = i
                    break

            # 2. 上文段落（标题后到图片行之间，自下而上收集）
            pre_lines = md_lines[head_index + 1:line_idx]
            pre_context = self._collect_context(pre_lines, max_tokens, from_tail=True)

            # 3. 下文边界（到下一个标题为止）
            section_index = len(md_lines)
            for i in range(line_idx + 1, len(md_lines)):
                if _HEADING_RE.match(md_lines[i]):
                    section_index = i
                    break

            # 4. 下文段落（图片行到下个标题之间，自上而下收集）
            post_lines = md_lines[line_idx + 1:section_index]
            post_context = self._collect_context(post_lines, max_tokens, from_tail=False)

            return head_title, pre_context, post_context

        return "", "", ""

    def _collect_context(self, lines: List[str], max_tokens: int, from_tail: bool) -> str:
        """从行列表收集段落，累计 ≤ max_tokens（token 计量）。

        - 空行天然分段；其它图片引用形成的段落跳过
        - from_tail=True：从末尾（靠近图片一侧）开始收集（上文场景）
        - 不足一整段时对边界段落按 token 截断
        """
        # 1. 分段（跳过图片引用段落）
        paragraphs: List[str] = []
        current: List[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                if current:
                    paragraphs.append("\n".join(current))
                    current = []
                continue
            if _IMG_LINE_RE.match(stripped):
                if current:
                    paragraphs.append("\n".join(current))
                    current = []
                continue
            current.append(line)
        if current:
            paragraphs.append("\n".join(current))

        if not paragraphs:
            return ""

        # 2. 从靠近图片一侧开始收集
        ordered = list(reversed(paragraphs)) if from_tail else paragraphs
        selected: List[str] = []
        total = 0
        for para in ordered:
            p_len = count_tokens(para)
            if total + p_len <= max_tokens:
                selected.append(para)
                total += p_len
            else:
                # 边界段落按 token 截断补齐
                remain = max_tokens - total
                if remain > 0:
                    piece = truncate_by_tokens(para, remain)
                    if piece:
                        selected.append(piece)
                        total += count_tokens(piece)
                break

        # 3. 恢复原文顺序
        if from_tail:
            selected.reverse()
        return "\n\n".join(selected)

    # ==================== VLM 摘要 ====================

    def _build_vlm_client(self, config) -> OpenAI:
        """构建 VLM 客户端（确定性配置失败直接报错）。"""
        try:
            return OpenAI(api_key=config.openai_api_key, base_url=config.openai_api_base)
        except Exception as e:
            raise RuntimeError(f"[{self.name}] VLM 客户端创建失败: {e}")

    def _get_img_summary(self, config, client: OpenAI, document_title: str,
                         img_path: str, images_context: Tuple[str, str, str]) -> Optional[str]:
        """VLM 生成图片摘要：串行阻塞调用，退避重试 3 次（2s/4s/8s），失败返回 None。

        images_context: (最近标题, 上文, 下文)
        """
        section_title, pre_context, post_context = images_context

        context_parts = []
        if section_title:
            context_parts.append(section_title)
        if pre_context:
            context_parts.append(pre_context)
        if post_context:
            context_parts.append(post_context)
        final_context = "\n".join(context_parts) if context_parts else "暂无可用上下文"

        # 读取图片（读取失败视为该图摘要失败，返回 None 走占位）
        try:
            with open(img_path, "rb") as f:
                local_img_content = base64.b64encode(f.read()).decode("utf-8")
        except Exception as e:
            self.logger.warning(f"图片文件读取失败 {img_path}: {e}")
            return None

        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.chat.completions.create(
                    model=config.vl_model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"""任务：为Markdown文档中的图片生成一个简短的中文标题。
                                    背景信息：
                                        1. 所属文档标题："{document_title}"
                                        2. 图片上下文：{final_context}
                                        请结合图片视觉内容和上述上下文信息，用中文简要总结这张图片的内容，
                                        生成一个精准的中文标题（不要包含"图片"二字）。""",
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{local_img_content}"
                                    }
                                }
                            ]
                        }
                    ]
                )
                summary = (response.choices[0].message.content or "").strip()
                if summary:
                    return summary
                self.logger.warning(f"VLM 返回空摘要（第{attempt}/{max_attempts}次）: {img_path}")
            except Exception as e:
                self.logger.warning(f"图片摘要生成失败（第{attempt}/{max_attempts}次）{img_path}: {e}")
            if attempt < max_attempts:
                time.sleep(2 ** attempt)  # 2s / 4s / 8s
        return None

    # ==================== 限流 ====================

    def _enforce_rate_limit(self, request_timestamps: deque, max_requests: int, window_seconds: int = 60):
        """固定速率限流（串行阻塞调用前检查）。"""
        current_time = time.time()

        # 移除窗口外的时间戳
        while request_timestamps and current_time - request_timestamps[0] >= window_seconds:
            request_timestamps.popleft()

        # 达到上限则等待
        if len(request_timestamps) >= max_requests:
            sleep_duration = window_seconds - (current_time - request_timestamps[0])
            if sleep_duration > 0:
                self.logger.info(f"达到速率限制，暂停 {sleep_duration:.2f} 秒...")
                time.sleep(sleep_duration)

            current_time = time.time()
            while request_timestamps and current_time - request_timestamps[0] >= window_seconds:
                request_timestamps.popleft()

        request_timestamps.append(current_time)

    # ==================== MinIO 上传 ====================

    def _upload_to_minio(self, minio_client, config, img_path: Path, document_name: str) -> str:
        """单张图片上传 MinIO：失败退避重试 2 次，仍失败报错中断（避免 md 引用悬挂）。

        返回远程 URL。
        """
        object_name = f"{document_name}/{img_path.name}"
        max_attempts = 3  # 首次 + 重试 2 次
        last_err = None
        for attempt in range(1, max_attempts + 1):
            try:
                minio_client.fput_object(config.minio_bucket, object_name, str(img_path))
                remote_url = config.get_minio_base_url() + "/" + config.minio_bucket + "/" + object_name
                self.logger.info(f"{img_path.name} 图片上传到 minio 成功")
                return remote_url
            except Exception as e:
                last_err = e
                self.logger.warning(f"{img_path.name} 上传到 minio 失败（第{attempt}/{max_attempts}次）: {e}")
                if attempt < max_attempts:
                    time.sleep(2 ** (attempt - 1))  # 1s / 2s
        raise RuntimeError(
            f"[{self.name}] 图片上传 MinIO 重试 {max_attempts} 次仍失败，导入中断: "
            f"file={document_name}, img={img_path}, 错误: {last_err}"
        )

    # ==================== 备份 ====================

    def _backup_new_md_file(self, md_path_obj: Path, new_md_content: str) -> str:
        self.log_step("step5", "备份新文件")

        new_file_path = md_path_obj.with_name(
            f"{md_path_obj.stem}_new{md_path_obj.suffix}"
        )

        try:
            with open(new_file_path, "w", encoding="utf-8") as f:
                f.write(new_md_content)
            self.logger.info(f"处理后的文件已备份至: {new_file_path}")
        except IOError as e:
            self.logger.error(f"写入新文件失败 {new_file_path}: {e}")
            raise RuntimeError(f"文件写入失败: {e}")

        return str(new_file_path)


############ 测试 ###############
if __name__ == "__main__":
    setup_logging()
    img_md_node = MarkDownImageNode()

    state = {
        "md_path": r"./temp-files/大理洱海环湖攻略/大理洱海环湖攻略.md"
    }

    result = img_md_node.process(state)
    content = result.get("md_content", "")
    # 打印替换效果预览
    for line in content.split("\n"):
        if "[图片" in line or "![" in line:
            print(line[:120])
