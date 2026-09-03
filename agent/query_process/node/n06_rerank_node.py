"""Rerank 精排节点（查询侧 n06，检索侧 v2）

设计规格（与用户共同确认）：
- 输入只有 local_chunks（n05 RRF 融合产物）；web/天气不进精排（独立上下文直达 n07）
- 流程：get_reranker_model() → Q-D 打分 → 降序 → 断崖截断（四键沿用现值）→ rerank_top_n(5) 硬截断
- 保底：rerank 模型获取失败/打分异常 → 按 rrf_score 顺序直接截 rerank_top_n，不返回空
- 文档结构携带 file_title（供 n07 引用「文件标题 > 章节标题」使用）
"""

from typing import Dict, Any, List

from agent.query_process.base import BaseNode
from agent.query_process.state import QueryGraphState
from utils.bge_rerank_util import get_reranker_model


class RerankNode(BaseNode):
    name = "rerank_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 1. 格式化本地切片（web 不再混入精排）
        local_chunks = state.get('local_chunks') or []
        docs = self._format_local_docs(local_chunks)

        if not docs:
            state['reranked_docs'] = []
            return state

        # 2. Rerank 精排（Q 对 original_query 打分；多子查询共享一个原始问题）
        user_query = (state.get('original_query') or '').strip()
        reranked_docs = self._rerank_docs(user_query, docs)

        # 3. 断崖截断（沿用现值四键）
        cutoff_docs = self._cliff_cutoff(reranked_docs)

        # 4. rerank_top_n 硬截断
        state['reranked_docs'] = cutoff_docs[: self.config.rerank_top_n]

        self.logger.info(f"Rerank 完成：候选 {len(docs)} 条 → 输出 {len(state['reranked_docs'])} 条")
        return state

    # ==================== 文档格式化 ====================

    def _format_local_docs(self, local_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """RRF 切片 → 精排输入结构（只保留有内容的切片）。"""
        docs = []
        for chunk in local_chunks:
            if not isinstance(chunk, dict):
                continue
            content = (chunk.get('content') or '').strip()
            if not content:
                continue
            docs.append({
                "chunk_id": chunk.get('chunk_id'),
                "content": content,
                "title": (chunk.get('title') or '').strip(),
                "file_title": (chunk.get('file_title') or '').strip(),
                "destination": (chunk.get('destination') or '').strip(),
                "chunk_type": (chunk.get('chunk_type') or '').strip(),
                "rrf_score": chunk.get('rrf_score'),
                "source": "local",
            })
        return docs

    # ==================== 精排 ====================

    def _rerank_docs(self, user_query: str, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Q-D 打分 → 降序。模型失败/打分异常时按 rrf_score 保底截 rerank_top_n，不返回空。"""

        def fallback_by_rrf() -> List[Dict[str, Any]]:
            ordered = sorted(docs, key=lambda d: d.get('rrf_score') or 0.0, reverse=True)
            return [{**d, "score": None} for d in ordered[: self.config.rerank_top_n]]

        rerank_model = get_reranker_model()
        if rerank_model is None:
            self.logger.warning("Rerank 模型获取失败，按 rrf_score 保底截断")
            return fallback_by_rrf()

        if not user_query:
            self.logger.warning("original_query 为空，无法构建 Q-D 对，按 rrf_score 保底")
            return fallback_by_rrf()

        # 构建 Q->D pair 对 [(Q,D1), (Q,D2), ...]
        query_doc_content_pairs = [(user_query, doc.get('content')) for doc in docs]
        try:
            rerank_scores = rerank_model.compute_score(sentence_pairs=query_doc_content_pairs)
            # 单条时 FlagEmbedding 返回标量
            if isinstance(rerank_scores, (int, float)):
                rerank_scores = [rerank_scores]

            scored = [{**doc, "score": score} for doc, score in zip(docs, rerank_scores)]
            return sorted(scored, key=lambda x: x["score"], reverse=True)
        except Exception as e:
            self.logger.error(f"Rerank 打分失败：{e}，按 rrf_score 保底截断")
            return fallback_by_rrf()

    # ==================== 断崖截断（沿用现值） ====================

    def _cliff_cutoff(self, ranked_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """断崖检测截断：相邻得分差距超过阈值时截断（rerank_max_top_k/min_top_k/gap_ratio/gap_abs）。"""
        if not ranked_docs:
            return []

        upper_bound = min(self.config.rerank_max_top_k, len(ranked_docs))
        lower_bound = min(self.config.rerank_min_top_k, upper_bound)

        cutoff_pos = upper_bound
        for i in range(lower_bound - 1, upper_bound - 1):
            current_score = ranked_docs[i].get("score")
            next_score = ranked_docs[i + 1].get("score")

            if current_score is None or next_score is None:
                continue

            abs_gap = current_score - next_score
            rel_gap = abs_gap / (abs(current_score) + 1e-6)

            if abs_gap >= self.config.rerank_gap_abs or rel_gap >= self.config.rerank_gap_ratio:
                cutoff_pos = i + 1
                self.logger.debug(
                    f"断崖检测: 位置 {i + 1}, abs_gap={abs_gap:.4f}, rel_gap={rel_gap:.4f}"
                )
                break

        return ranked_docs[:cutoff_pos]


if __name__ == "__main__":
    from agent.query_process.base import setup_logging

    setup_logging()

    print("=" * 60)
    print("开始测试: 重排序节点 (RerankNode)")
    print("=" * 60)

    mock_state = {
        "original_query": "大理3天怎么玩？",
        "local_chunks": [
            {"chunk_id": "local_1", "title": "洱海环湖", "file_title": "大理攻略",
             "content": "洱海环湖骑行是最经典的玩法，全程约120公里，建议分两天完成。",
             "destination": "大理", "chunk_type": "content", "rrf_score": 0.032},
            {"chunk_id": "local_2", "title": "崇圣寺三塔", "file_title": "大理攻略",
             "content": "崇圣寺三塔是大理的标志性建筑，门票75元，游览约2小时。",
             "destination": "大理", "chunk_type": "content", "rrf_score": 0.028},
            {"chunk_id": "local_3", "title": "丽江古城", "file_title": "丽江攻略",
             "content": "丽江古城维护费50元。", "destination": "丽江",
             "chunk_type": "content", "rrf_score": 0.015},
        ],
    }

    node = RerankNode()
    result = node.process(mock_state)

    print("\n【精排结果】:")
    for i, doc in enumerate(result["reranked_docs"], 1):
        score = doc.get('score')
        score_str = f"{score:.4f}" if score is not None else "N/A"
        print(f"[{i}] score={score_str} rrf={doc.get('rrf_score')} | {doc['title']} | {doc['content'][:40]}...")

    print("-" * 60)
    print("测试完成")
