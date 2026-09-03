"""
token 计量工具（基于 BGE-M3 tokenizer）

设计规格（与用户共同确认）：
- 计量单位全面改为 token，与嵌入模型 BGE-M3 使用同一套 tokenizer，保证切分预算与嵌入输入一致
- 单例懒加载：优先复用已加载的 BGEM3EmbeddingFunction 内部 tokenizer（避免重复加载模型），
  否则用 AutoTokenizer 从 BGE_M3_PATH 加载
- 加载失败 → 降级为字符估算（len(text)），每进程只告警一次，不阻塞导入流程
"""

import logging
import os
from typing import List, Optional

logger = logging.getLogger(__name__)

# 模块级单例
_tokenizer = None
_tokenizer_checked = False  # 是否已尝试加载（含失败），避免重复尝试
_fallback_warned = False    # 降级估算只告警一次


def _get_tokenizer():
    """单例懒加载 tokenizer。

    优先级：
    1. 已加载的 BGEM3EmbeddingFunction 内部 tokenizer（bge_m3_ef.model.tokenizer）
    2. AutoTokenizer.from_pretrained(BGE_M3_PATH)
    加载失败返回 None（调用方降级为字符估算）。
    """
    global _tokenizer, _tokenizer_checked
    if _tokenizer_checked:
        return _tokenizer
    _tokenizer_checked = True

    # 1. 复用已加载的 BGE-M3 嵌入模型内部 tokenizer
    try:
        from utils.bge_m3_embedding_util import get_beg_m3_embedding_model
        ef = get_beg_m3_embedding_model()
        if ef is not None and hasattr(ef, "model") and hasattr(ef.model, "tokenizer"):
            _tokenizer = ef.model.tokenizer
            logger.info("token 计量复用 BGE-M3 嵌入模型内部 tokenizer")
            return _tokenizer
    except Exception as e:
        logger.debug(f"复用 BGE-M3 内部 tokenizer 失败: {e}")

    # 2. 独立加载
    try:
        from transformers import AutoTokenizer
        model_path = os.getenv("BGE_M3_PATH", "BAAI/bge-m3")
        _tokenizer = AutoTokenizer.from_pretrained(model_path)
        logger.info(f"token 计量加载 tokenizer: {model_path}")
        return _tokenizer
    except Exception as e:
        _tokenizer = None
        logger.warning(f"tokenizer 加载失败，token 计量降级为字符估算: {e}")
        return _tokenizer


def count_tokens(text: str) -> int:
    """计算文本 token 数。tokenizer 不可用时降级为字符数估算（每进程告警一次）。"""
    global _fallback_warned
    if not text:
        return 0
    tok = _get_tokenizer()
    if tok is not None:
        try:
            return len(tok.encode(text))
        except Exception:
            pass
    if not _fallback_warned:
        logger.warning("tokenizer 不可用，token 计量降级为字符估算（结果偏大）")
        _fallback_warned = True
    return len(text)


def truncate_by_tokens(text: str, max_tokens: int) -> str:
    """按 token 从尾部截断（头部保留），超长部分丢弃。"""
    if not text or max_tokens <= 0:
        return ""
    tok = _get_tokenizer()
    if tok is not None:
        try:
            ids = tok.encode(text)
            if len(ids) <= max_tokens:
                return text
            return tok.decode(ids[:max_tokens], skip_special_tokens=True).strip()
        except Exception:
            pass
    # 降级：字符截断
    return text[:max_tokens]


def split_by_tokens_tail(text: str, max_tokens: int) -> str:
    """取文本尾部 ≤ max_tokens 的部分（overlap / 尾部截取用）。"""
    if not text or max_tokens <= 0:
        return ""
    tok = _get_tokenizer()
    if tok is not None:
        try:
            ids = tok.encode(text)
            if len(ids) <= max_tokens:
                return text
            return tok.decode(ids[-max_tokens:], skip_special_tokens=True).strip()
        except Exception:
            pass
    return text[-max_tokens:]


def hard_split_by_tokens(text: str, max_tokens: int) -> List[str]:
    """按 token 硬切文本（无分隔符兜底），返回切片列表。

    仅用于超长无标点文本 / 超大代码块的最后防线，切点不保证语义边界。
    """
    if not text:
        return []
    if max_tokens <= 0:
        raise ValueError("max_tokens 必须 > 0")
    tok = _get_tokenizer()
    if tok is not None:
        try:
            ids = tok.encode(text)
            if len(ids) <= max_tokens:
                return [text]
            pieces = []
            for i in range(0, len(ids), max_tokens):
                piece = tok.decode(ids[i:i + max_tokens], skip_special_tokens=True).strip()
                if piece:
                    pieces.append(piece)
            return pieces
        except Exception:
            pass
    # 降级：按字符硬切
    return [text[i:i + max_tokens] for i in range(0, len(text), max_tokens)
            if text[i:i + max_tokens].strip()]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cases = [
        ("北京三日游攻略", 10),
        ("The Forbidden City is a palace complex in Beijing.", 5),
        ("a" * 100, 10),
    ]
    for text, n in cases:
        print(f"[{text[:20]}...] tokens={count_tokens(text)}")
        print(f"  truncate({n}) -> {truncate_by_tokens(text, n)[:30]}")
        print(f"  tail({n}) -> {split_by_tokens_tail(text, n)[:30]}")
    print("hard_split:", [p[:10] for p in hard_split_by_tokens("字" * 50, 10)])
