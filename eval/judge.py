"""judge 组件：LLM 裁判工厂 + BGE-M3 Embedding 适配器。

针对 ragas 0.4.x：
- LLM：`from ragas.llms import llm_factory(model=..., client=openai.OpenAI(...), mode=...)`
  （LangchainLLMWrapper 已弃用）
- Embedding：继承 `ragas.embeddings.base.BaseRagasEmbedding`，实现 embed_text / aembed_text
  （LangchainEmbeddingsWrapper 已弃用）

judge 与被测生成模型建议不同源：用云端评本地生成的答案，避免"自己评自己"偏差。
默认 judge_provider=cloud；本地 serving 不支持 response_format 时用 MD_JSON。
"""

import logging
from typing import List, Optional

# 必须在任何 ragas 导入之前应用兼容补丁（修复 ragas 0.4.3 与新版 langchain-community 的
# vertexai 导入不兼容），否则 import ragas 会抛 ModuleNotFoundError。
from eval._ragas_compat import patch_ragas_compat

patch_ragas_compat()

from eval.config_eval import get_eval_config

logger = logging.getLogger(__name__)

# ==================== ragas 依赖守卫 ====================

def _require_ragas():
    """确保 ragas 已安装，否则给出友好提示。"""
    try:
        import ragas  # noqa: F401
    except ImportError:
        raise RuntimeError(
            "评估依赖未安装。请执行：uv sync --extra eval\n"
            "（或本地隔离环境：envs/default/python -m pip install \"ragas>=0.4.3,<0.5\"）"
        ) from None


# ==================== LLM 裁判工厂 ====================

_judge_llm_cache = {}


def get_judge_llm():
    """获取 ragas judge LLM 实例（全局单例缓存）。

    provider 与模型来自 eval config；cloud/local 的 base_url/api_key 分派：
    - cloud: eval_judge_base_url 或 openai_api_base；key 取 eval_judge_api_key 或 openai_api_key
    - local: eval_judge_base_url 或 local_llm_base_url；key 取 eval_judge_api_key 或 local_llm_api_key
    """
    _require_ragas()
    from ragas.llms import llm_factory

    cfg = get_eval_config()
    cache_key = (cfg.judge_provider, cfg.judge_model, cfg.judge_mode)
    if cache_key in _judge_llm_cache:
        return _judge_llm_cache[cache_key]

    base_url, api_key = _resolve_endpoint(cfg)
    import openai

    # 必须用异步客户端：ragas 0.4.3 的 InstructorLLM 打分走 agenerate()（async），
    # 同步 openai.OpenAI 会抛 "Cannot use agenerate() with a synchronous client"。
    # 实测（2026-09-02，GLM-4.7-Flash 真实打分）：用 AsyncOpenAI 后 agenerate 可正常调用。
    #
    # 注意：此处不要再向 llm_factory 传 mode=...。ragas 0.4.3 对 openai 提供者会在
    # _get_instructor_client 内部自动 instructor.from_openai(client, mode=Mode.JSON)，
    # 我们若再传 mode 会被透传到 create() 与 patch 固化的 mode 撞车，报
    # "handle_response_model() got multiple values for keyword argument 'mode'"。
    # 故 EVAL_JUDGE_MODE 配置项对 ragas 0.4.3 无效（其已锁定 JSON），保留字段仅作记录。
    client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key or "empty")
    llm = llm_factory(model=cfg.judge_model, client=client)
    _judge_llm_cache[cache_key] = llm
    logger.info("judge LLM 已初始化: provider=%s model=%s mode=%s",
                cfg.judge_provider, cfg.judge_model, cfg.judge_mode)
    return llm


def _resolve_endpoint(cfg):
    """解析 judge 的 base_url / api_key。"""
    from conf.config import get_config
    conf = get_config()

    if cfg.judge_base_url:
        base_url = cfg.judge_base_url
    elif cfg.judge_provider == "local":
        base_url = conf.local_llm_base_url or cfg.judge_base_url
    else:
        base_url = conf.openai_api_base or cfg.judge_base_url

    if cfg.judge_api_key:
        api_key = cfg.judge_api_key
    elif cfg.judge_provider == "local":
        api_key = conf.local_llm_api_key or cfg.judge_api_key
    else:
        api_key = conf.openai_api_key or cfg.judge_api_key

    if not base_url:
        raise RuntimeError(
            f"judge endpoint 未配置（provider={cfg.judge_provider}）。"
            "请设置 EVAL_JUDGE_BASE_URL / EVAL_JUDGE_API_KEY，或 OPENAI_API_BASE/OPENAI_API_KEY。"
        )
    return base_url, api_key


# ==================== Embedding 适配器 ====================

def _embed_bge_m3(texts: List[str]) -> List[List[float]]:
    """用项目 BGE-M3 批量嵌入文本，仅取 dense 向量。

    稀疏向量（sparse）主要用于检索阶段的 hybrid search，评估阶段不需要。
    """
    from utils.bge_m3_embedding_util import get_beg_m3_embedding_model, generate_hybrid_embeddings
    model = get_beg_m3_embedding_model()
    if model is None:
        raise RuntimeError("BGE-M3 模型初始化失败（检查 BGE_M3_PATH / BGE_DEVICE）")
    result = generate_hybrid_embeddings(model, list(texts))
    if result is None:
        raise RuntimeError("BGE-M3 嵌入生成失败")
    return result["dense"]


# 依 ragas 是否安装，动态选择基类；未安装时退化为鸭子类型（供冒烟/无 embedding 指标场景）
try:
    from ragas.embeddings.base import BaseRagasEmbedding as _BaseRagasEmbedding
    _HAS_RAGAS_EMBED = True
except ImportError:  # pragma: no cover
    _BaseRagasEmbedding = object
    _HAS_RAGAS_EMBED = False


class BgeM3RagasEmbedding(_BaseRagasEmbedding):
    """把项目 BGE-M3 包装成 ragas 的 embedding 计算器（BaseRagasEmbedding 真子类）。

    实现抽象方法 embed_text / aembed_text；重载 embed_texts / aembed_texts
    以复用项目批量嵌入（一次 encode 多条），异步经线程池转同步避免阻塞事件循环。
    """

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return _embed_bge_m3(texts)

    def embed_text(self, text: str) -> List[float]:
        return _embed_bge_m3([text])[0]

    async def aembed_texts(self, texts: List[str]) -> List[List[float]]:
        import asyncio
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _embed_bge_m3, texts)

    async def aembed_text(self, text: str) -> List[float]:
        import asyncio
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda t: _embed_bge_m3([t])[0], text)


def get_judge_embeddings():
    """获取 ragas 可用的 embedding 计算器（bge_m3 / cloud）。

    - bge_m3（默认）：复用项目本地 BGE-M3，不出网、与检索侧同语义空间。
    - cloud：走 ragas 内置 embedding_factory（openai），用于本地 GPU 不可用时。
    """
    cfg = get_eval_config()
    if cfg.embedding_provider == "cloud":
        _require_ragas()
        from ragas.embeddings import embedding_factory
        return embedding_factory("openai", model=cfg.embedding_model)
    return BgeM3RagasEmbedding()
