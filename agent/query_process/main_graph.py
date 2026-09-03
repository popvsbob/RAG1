"""查询流程主图（检索侧 v2）

使用 LangGraph 构建旅游知识库查询工作流。

终版结构（7 实节点 + 2 虚节点）::

    intent_recognition_node (n01，内含闲聊联网判断第二次调用)
            │  route_after_intent
            ├── clarify_question 非空 ──────────────────────────────────────┐
            ├── chitchat 且 need_web=False ─────────────────────────────────┤
            ├── chitchat 且 need_web=True ──> mcp_node ── route_after_mcp ──┤
            └── planning / qa ──> multi_search(虚) ──┬─> vector_search_node ─┐
                                    (n02 稠密)       └─> keyword_search_node ┤
                                        (n03 稀疏)    └─> mcp_node ──────────┤
                                                      (n04，planning/qa 时)   │
                                                                              v
                                                                join(虚) ─> rrf_node(n05)
                                                                              │
                                                                              v
                                                                rerank_node(n06) ─> answer_output_node(n07) ─> END

- 闲聊联网路径不经过 join/rrf/rerank（闲聊无本地检索，web 结果本就不进融合精排，绕行避免空跑）
- MCP 结果不进融合/精排，独立上下文直达答案生成
"""

from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
from dotenv import load_dotenv
from agent.query_process.state import QueryGraphState

from agent.query_process.node.n01_intent_recognition_node import IntentRecognitionNode
from agent.query_process.node.n02_vector_search_node import VectorSearchNode
from agent.query_process.node.n03_keyword_search_node import KeywordSearchNode
from agent.query_process.node.n04_web_search_node import McpNode
from agent.query_process.node.n05_rrf_node import RrfNode
from agent.query_process.node.n06_rerank_node import RerankNode
from agent.query_process.node.n07_answer_output_node import AnswerOutputNode

# 加载环境变量
load_dotenv()


def route_after_intent(state: QueryGraphState) -> str:
    """意图识别后的路由。

    - 反问（clarify_question 非空）→ 直达答案生成（透传，不调模型）
    - 闲聊且无需联网 → 直达答案生成（推荐引导直答）
    - 闲聊且需要联网 → mcp_node（web 结果独立上下文，不进融合精排）
    - planning / qa → multi_search（三路并行：稠密/稀疏/MCP）
    """
    if (state.get("clarify_question") or "").strip():
        return "answer_output_node"
    if state.get("intent") == "chitchat":
        return "mcp_node" if state.get("need_web") else "answer_output_node"
    return "multi_search"


def route_after_mcp(state: QueryGraphState) -> str:
    """MCP 节点后的路由。

    - 闲聊联网路径：绕行 join/rrf/rerank，直达答案生成（闲聊无本地检索，避免空跑两个节点）
    - planning / qa：进 join 汇合稠密/稀疏两路
    """
    if state.get("intent") == "chitchat":
        return "answer_output_node"
    return "join"


def create_query_graph() -> CompiledStateGraph:
    """创建查询流程图（检索侧 v2）。"""

    # 1. 定义 LangGraph 工作流
    workflow = StateGraph(QueryGraphState)  # type:ignore

    # 2. 实例化节点
    nodes = {
        "intent_recognition_node": IntentRecognitionNode(),
        "multi_search": lambda x: x,      # 虚节点：三路检索分发
        "vector_search_node": VectorSearchNode(),
        "keyword_search_node": KeywordSearchNode(),
        "mcp_node": McpNode(),
        "join": lambda x: {},             # 虚节点：多路搜索汇合
        "rrf_node": RrfNode(),
        "rerank_node": RerankNode(),
        "answer_output_node": AnswerOutputNode(),
    }

    # 3. 添加节点
    for name, node in nodes.items():
        workflow.add_node(name, node)  # type:ignore

    # 4. 设置入口点
    workflow.set_entry_point("intent_recognition_node")

    # 5. 条件边：意图识别后路由（反问/闲聊直答/闲聊联网/常规检索）
    workflow.add_conditional_edges(
        "intent_recognition_node",
        route_after_intent,
        {
            "multi_search": "multi_search",
            "mcp_node": "mcp_node",
            "answer_output_node": "answer_output_node",
        },
    )

    # 6. 多路搜索分发（并行执行：稠密 / 稀疏 / MCP）
    workflow.add_edge("multi_search", "vector_search_node")
    workflow.add_edge("multi_search", "keyword_search_node")
    workflow.add_edge("multi_search", "mcp_node")

    # 7. 稠密/稀疏两路汇合；MCP 按意图路由（闲聊绕行 join）
    workflow.add_edge("vector_search_node", "join")
    workflow.add_edge("keyword_search_node", "join")
    workflow.add_conditional_edges(
        "mcp_node",
        route_after_mcp,
        {
            "join": "join",
            "answer_output_node": "answer_output_node",
        },
    )

    # 8. 顺序边：join → RRF → Rerank → 答案生成
    workflow.add_edge("join", "rrf_node")
    workflow.add_edge("rrf_node", "rerank_node")
    workflow.add_edge("rerank_node", "answer_output_node")
    workflow.add_edge("answer_output_node", END)

    # 9. 返回可运行的状态
    return workflow.compile()


# 创建全局图实例
query_app = create_query_graph()


if __name__ == "__main__":
    from agent.query_process.base import setup_logging

    setup_logging()

    print("=" * 60)
    print("开始测试: 查询流程主图 (main_graph v2)")
    print("=" * 60)

    # ---- 测试场景 1：planning 完整链路（意图识别 → 三路检索 → RRF → Rerank → 答案）----
    print("\n【场景 1】: planning 完整链路")
    print("-" * 60)

    mock_state_1 = {
        "original_query": "帮我规划一下大理3天的行程",
        "session_id": "test_session_main_graph_v2",
    }
    print(f"  查询: {mock_state_1['original_query']}")

    result_1 = query_app.invoke(mock_state_1)
    print(f"\n  【结果】:")
    print(f"  意图: {result_1.get('intent')}")
    print(f"  参数: {result_1.get('params')}")
    print(f"  子查询: {result_1.get('sub_queries')}")
    answer_1 = result_1.get("answer", "")
    print(f"  答案: {answer_1[:300]}...")
