"""RRF 融合节点（查询侧 n05，检索侧 v2）

设计规格（与用户共同确认）：
- 融合对象：全部子查询的稠密+稀疏命中列表（≤ 2×max_sub_queries 个列表）
- 公式：score = Σ weight/(k + rank)，k=rrf_k(60)；同一 chunk 多列表命中自然累加（双路/多主题共识加权）
- chunk_id 去重；降序截断 rrf_max_results(30)
- 输出 local_chunks：entity 字段 + rrf_score + hit_lists + hit_sub_queries
- 全空 → local_chunks=[]，照常走 n06/n07（n07 走"知识库无结果"分支）

替代旧版"embedding+hyde 两路融合"（HyDE 已删除）。
"""

from typing import Dict, Any, List, Tuple

from agent.query_process.base import BaseNode
from agent.query_process.state import QueryGraphState


class RrfNode(BaseNode):
    name = "rrf_node"

    def __init__(self):
        super().__init__()
        self._top_k = self.config.rrf_max_results
        self._rrf_k = self.config.rrf_k

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 1. 收集全部子查询的稠密+稀疏命中列表（输入结构见 n02/n03 _normalize_hits）
        dense_lists = state.get('dense_hits') or []
        sparse_lists = state.get('sparse_hits') or []

        rrf_inputs = [(self._normalize_input(lst), 1.0) for lst in dense_lists]
        rrf_inputs += [(self._normalize_input(lst), 1.0) for lst in sparse_lists]

        # 防御：过滤空列表
        rrf_inputs = [(docs, w) for docs, w in rrf_inputs if docs]

        if not rrf_inputs:
            self.logger.warning("稠密/稀疏各路命中均为空，local_chunks 置空")
            state['local_chunks'] = []
            return state

        # 2. RRF 融合（chunk_id 去重，多列表命中累加得分）
        rrf_merge_results: List[Tuple[Dict[str, Any], float]] = self._rrf_merge(rrf_inputs, self._rrf_k, self._top_k)

        # 3. 输出 local_chunks（文档 + rrf_score）
        local_chunks = [dict(doc, rrf_score=score) for doc, score in rrf_merge_results]

        self.logger.info(
            f"RRF 融合完成：{len(rrf_inputs)} 路输入，去重后 {len(local_chunks)} 条"
        )
        if rrf_merge_results:
            scores = [s for _, s in rrf_merge_results]
            self.logger.info(f"分数范围: [{min(scores):.6f}, {max(scores):.6f}]")

        # 4. 更新 state
        state['local_chunks'] = local_chunks
        return state

    def _normalize_input(self, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        统一处理各路检索结果：取 entity，并保留包装层的 chunk_id/distance/sub_query_idx。
        输入元素结构：{chunk_id, distance, sub_query_idx, entity}（见 n02/n03）。
        """
        normalized = []
        if not hits:
            return []
        for doc in hits:
            if not isinstance(doc, dict):
                continue
            entity = doc.get('entity')
            if not isinstance(entity, dict) or not entity:
                continue

            item = dict(entity)
            # chunk_id：优先 entity 内字段，缺失时取包装层
            chunk_id = entity.get('chunk_id') or doc.get('chunk_id')
            if not chunk_id:
                continue
            item['chunk_id'] = chunk_id
            if doc.get('distance') is not None:
                item.setdefault('distance', doc.get('distance'))
            if doc.get('sub_query_idx') is not None:
                item.setdefault('sub_query_idx', doc.get('sub_query_idx'))
            normalized.append(item)
        return normalized

    def _rrf_merge(self, rrf_inputs, rrf_k: int, top_k: int) -> List[Tuple[Dict[str, Any], float]]:
        """
        RRF 公式计算每个文档总得分，降序排序后截断。
        同一 chunk 命中多个列表：得分累加，并累计 hit_lists / hit_sub_queries 供调试与保底排序。
        """
        chunk_scores: Dict[str, float] = {}
        chunk_data: Dict[str, Dict[str, Any]] = {}

        for rrf_input, weight in rrf_inputs:
            for rank, doc in enumerate(rrf_input, 1):
                chunk_id = doc.get('chunk_id')
                if not chunk_id:
                    continue
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, float(0)) + weight / (rrf_k + rank)

                existing = chunk_data.setdefault(chunk_id, doc)
                # 命中统计（多列表共识）
                existing['hit_lists'] = existing.get('hit_lists', 0) + 1
                sq_idx = doc.get('sub_query_idx')
                if sq_idx is not None:
                    idxs = existing.setdefault('hit_sub_queries', [])
                    if sq_idx not in idxs:
                        idxs.append(sq_idx)

        sorted_results = sorted(
            [(chunk_data[cid], score) for cid, score in chunk_scores.items()],
            key=lambda x: x[1], reverse=True
        )
        return sorted_results[:top_k] if top_k else sorted_results


if __name__ == "__main__":
    from agent.query_process.base import setup_logging

    setup_logging()

    print("=" * 60)
    print("开始测试: RRF 融合节点 (RrfNode)")
    print("=" * 60)

    # 模拟 2 子查询 × 稠密/稀疏 两路：
    # chunk_1 双路命中（预期最高分）；chunk_2/3/4 单路命中
    mock_state = {
        "dense_hits": [
            [
                {"chunk_id": "chunk_1", "distance": 0.9, "sub_query_idx": 0,
                 "entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1", "title": "t1"}},
                {"chunk_id": "chunk_2", "distance": 0.8, "sub_query_idx": 0,
                 "entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2", "title": "t2"}},
            ],
            [
                {"chunk_id": "chunk_3", "distance": 0.85, "sub_query_idx": 1,
                 "entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3", "title": "t3"}},
            ],
        ],
        "sparse_hits": [
            [
                {"chunk_id": "chunk_1", "distance": 5.2, "sub_query_idx": 0,
                 "entity": {"chunk_id": "chunk_1", "content": "稀疏搜索结果#1", "title": "t1"}},
                {"chunk_id": "chunk_4", "distance": 4.8, "sub_query_idx": 0,
                 "entity": {"chunk_id": "chunk_4", "content": "稀疏搜索结果#4", "title": "t4"}},
            ],
            [],
        ],
    }

    node = RrfNode()
    result = node.process(mock_state)

    print("\n【融合结果】:")
    for i, chunk in enumerate(result.get("local_chunks", []), 1):
        print(f"[{i}] chunk_id={chunk.get('chunk_id')} rrf_score={chunk.get('rrf_score'):.6f} "
              f"hit_lists={chunk.get('hit_lists')} hit_sub_queries={chunk.get('hit_sub_queries')} "
              f"- {chunk.get('content')}")

    print("-" * 60)
    print("测试完成")
