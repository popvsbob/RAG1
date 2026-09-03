"""关键词检索节点（查询侧 n03，检索侧 v2，新文件）

设计规格（与用户共同确认）：
- 与 n02 向量检索完全同构，仅三处不同：
  * anns_field="sparse_vector"
  * data=[{token_id: weight}] 字典（BGE-M3 稀疏向量，与导入侧入库格式一致）
  * search_params={"metric_type": "IP"}（稀疏度量用内积）
- 每个子查询独立发一次稀疏 search()，limit=retrieve_top_k(30)
- 输出 sparse_hits：[[{chunk_id, distance, sub_query_idx, entity}, ...], ...]（与子查询等长）

替代旧 n03_hyde_search_node.py（HyDE 整体删除）。
"""

import logging
import json

from agent.query_process.node.n02_vector_search_node import VectorSearchNode

logging.basicConfig(level=logging.INFO)


class KeywordSearchNode(VectorSearchNode):
    """关键词检索节点：每子查询一次独立稀疏 search()（继承 n02，仅覆盖四项参数化属性）"""

    name = "keyword_search_node"

    hits_state_key = "sparse_hits"       # 写入 state 的键
    anns_field = "sparse_vector"         # 检索的向量字段
    metric_type = "IP"                   # 稀疏度量：内积
    vector_key = "sparse"                # generate_hybrid_embeddings 返回的键


if __name__ == '__main__':
    from agent.query_process.base import setup_logging

    setup_logging()

    print("=" * 60)
    print("开始测试: 关键词检索节点 (KeywordSearchNode)")
    print("=" * 60)

    mock_state = {
        "sub_queries": [
            {"query": "丽江古城门票价格", "destinations": ["丽江"]},
        ],
    }

    node = KeywordSearchNode()
    result = node.process(mock_state)

    for i, hits in enumerate(result.get("sparse_hits", [])):
        print(f"\n【子查询 {i}】命中 {len(hits)} 条")
        for h in hits[:3]:
            print(json.dumps(
                {"chunk_id": h.get("chunk_id"), "distance": h.get("distance"),
                 "title": (h.get("entity") or {}).get("title")},
                ensure_ascii=False))
