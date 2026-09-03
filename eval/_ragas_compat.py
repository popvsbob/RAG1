"""ragas 0.4.3 与新版 langchain-community 的兼容补丁。

背景（实测，2026-09-01）：
- ragas 0.4.3 的 `ragas/llms/base.py` 第 12-13 行无条件导入：
    from langchain_community.chat_models.vertexai import ChatVertexAI
    from langchain_community.llms import VertexAI
- 但 langchain-community 0.2.x 之后的版本已把 Google VertexAI 拆到独立包
  `langchain-google-vertexai`，并从 `chat_models/`、`llms/` 中移除了 vertexai 路径
  （0.3.31 / 0.4.2 均无）。
- 后果：只要安装新版 langchain-community，`import ragas` 就会抛
  ModuleNotFoundError，导致整个评估模块无法使用。

这两个符号（ChatVertexAI / VertexAI）在 ragas 0.4.3 中仅用于
`llms/base.py` 的 `MULTIPLE_COMPLETION_SUPPORTED` 判定列表（第 43-44 行），
不是核心评估功能。因此可安全地用占位对象 stub 掉对应模块，让 ragas 正常导入。

用法：在任何 `import ragas` 之前调用 `patch_ragas_compat()`。
本模块幂等（重复调用安全）；若目标模块真实存在则不动，直接放行。
"""

import logging
import sys
import types

logger = logging.getLogger(__name__)

# ragas 0.4.3 依赖、但新版 langchain-community 已移除的导入点
#   key = 缺失的模块名, value = (符号名列表)
_NEEDED_STUBS = {
    # langchain_community.llms 整个子包在新版中不存在
    "langchain_community.llms": ("VertexAI",),
    # langchain_community.chat_models.vertexai 在新版中不存在
    "langchain_community.chat_models.vertexai": ("ChatVertexAI",),
}


def _module_exists(name: str) -> bool:
    """判断模块是否能真实导入（不存在则抛 ImportError/ModuleNotFoundError）。"""
    try:
        __import__(name)
        return True
    except Exception:
        return False


def patch_ragas_compat() -> None:
    """幂等地为 ragas 0.4.3 缺失的 langchain_community 模块注入占位 stub。

    仅当目标模块真实缺失时才注入；已存在则跳过（不覆盖真实实现）。
    """
    for mod_name, symbols in _NEEDED_STUBS.items():
        if mod_name in sys.modules or _module_exists(mod_name):
            continue
        mod = types.ModuleType(mod_name)
        mod.__path__ = []  # 标记为包（无子模块），避免部分导入工具报错
        for sym in symbols:
            # 占位类：仅用于 MULTIPLE_COMPLETION_SUPPORTED 判定，不实例化
            setattr(mod, sym, object)
        sys.modules[mod_name] = mod
        logger.debug("ragas compat: 已 stub 缺失模块 %s (%s)", mod_name, ",".join(symbols))


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.DEBUG)
    patch_ragas_compat()
    import ragas  # noqa: F401
    print("ragas 兼容补丁验证通过，版本:", ragas.__version__)
