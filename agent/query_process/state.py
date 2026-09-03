"""查询流程状态类型定义（v2）

定义检索侧 v2 的查询状态结构和辅助函数。

相对 v1 的变化：
- 删除：embedding_chunks / hyde_embedding_chunks / rrf_chunks / web_search_docs /
  item_names / rewritten_query
- 新增：intent / need_web / clarify_question / params / sub_queries /
  dense_hits / sparse_hits / local_chunks / web_docs / weather_info
"""

from typing import TypedDict, List
import copy


class QueryGraphState(TypedDict):
    """
    Represents the state of our query graph.
    Attributes:
    各个属性的结构
    """
    session_id: str          # 会话ID
    message_id: str          # 消息ID
    request_id: str          # 请求唯一标识（API 层生成，用于全局事件总线定位；命令行/冒烟为空字符串）
    original_query: str      # 原始查询
    intent: str              # 意图：planning / qa / chitchat（n01 第一次调用输出）
    need_web: bool           # 闲聊联网判断结果（仅 chitchat 有意义；planning/qa 不依赖此字段）
    clarify_question: str    # 反问文本；非空则 n07 透传直出，不调模型
    params: dict             # 本轮合并后的完整参数快照（跨轮持久化在 MongoDB chat_session）
    sub_queries: List[dict]  # [{query, destinations:[城市...]}]，≤max_sub_queries；单主题时长度 1
    dense_hits: list         # n02 产出：每子查询的稠密命中列表 [{chunk_id, distance, sub_query_idx, entity}]
    sparse_hits: list        # n03 产出：同上结构（稀疏路）
    local_chunks: list       # n05 RRF 融合去重后的本地切片（含 rrf_score / hit_lists）
    web_docs: list           # n04 产出 [{title, snippet, url}]
    weather_info: dict       # n04 产出（仅 planning 有目的地时）{city, days, text}
    reranked_docs: list      # n06 精排输出（仅本地切片，web/天气不进精排）
    history: list            # 本轮加载历史
    answer: str              # 最终答案/反问/闲聊回复
    prompt: str              # 实际送入 LLM 的提示词（调试用）
    sources: list            # 结构化引用来源（n07 构建上下文时同步产出，编号与行内 [n] 一致）


# ==================== 默认状态 ====================

DEFAULT_STATE: QueryGraphState = {
    "session_id": "",          # 会话ID
    "message_id": "",          # 消息ID
    "request_id": "",          # 请求唯一标识（API 层生成；无注册时为空串）
    "original_query": "",      # 原始查询
    "intent": "",              # 意图
    "need_web": False,         # 闲聊联网判断
    "clarify_question": "",    # 反问文本
    "params": {},              # 参数快照
    "sub_queries": [],         # 子查询列表
    "dense_hits": [],          # 稠密检索命中
    "sparse_hits": [],         # 稀疏检索命中
    "local_chunks": [],        # RRF 融合后本地切片
    "web_docs": [],            # 联网搜索结果
    "weather_info": {},        # 天气信息
    "reranked_docs": [],       # 精排后的本地切片
    "history": [],             # 历史对话
    "answer": "",              # 答案
    "prompt": "",              # 提示词
    "sources": [],             # 结构化引用来源
}

def create_default_state(**overrides) -> QueryGraphState:
    """创建默认状态，支持字段覆盖。

    Args:
        **overrides: 要覆盖的字段键值对。

    Returns:
        新的状态实例，包含默认值和覆盖值。

    """
    state = copy.deepcopy(DEFAULT_STATE)
    state.update(overrides)
    return state


def get_default_state() -> QueryGraphState:
    """获取默认状态副本。

    Returns:
        状态副本，避免修改全局默认值。
    """
    return copy.deepcopy(DEFAULT_STATE)


graph_default_state = DEFAULT_STATE
