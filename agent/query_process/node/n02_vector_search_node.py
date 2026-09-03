"""向量检索节点（查询侧 n02，检索侧 v2）

设计规格（与用户共同确认）：
- 每个子查询独立发一次稠密 search()（不再使用 hybrid_search 库内融合）：
  * anns_field="dense_vector"，metric=COSINE（与导入侧稠密索引一致）
  * filter=destination in [识别城市, "UNKNOWN"]（标量过滤先滤后 ANN；无城市时不带 filter 全库检索）
  * limit=retrieve_top_k(30)：喂饱 Rerank 候选池
- 批量嵌入：所有子查询一次 generate_hybrid_embeddings，稠密/稀疏向量各取所需
- 单子查询检索失败不中断：该路置空列表并记日志
- 输出 dense_hits：[[{chunk_id, distance, sub_query_idx, entity}, ...], ...]（与子查询等长）

Milvus 官方验证结论（2026-08-31，milvus.io v2.5.x）：
- MilvusClient.search(collection_name, data, anns_field, search_params, filter, limit, output_fields)
- 标量过滤参数名是 filter（非 expr），语义为先过滤后 ANN
- 返回嵌套列表，hit = {id, distance, entity: {...}}
"""

import logging
from typing import Any, Dict, List, Optional, Union

from agent.query_process.base import BaseNode
from agent.query_process.state import QueryGraphState
from utils.bge_m3_embedding_util import generate_hybrid_embeddings, get_beg_m3_embedding_model
from utils.milvus_util import get_milvus_client

logging.basicConfig(level=logging.INFO)

# 检索输出字段与导入侧 v2 集合 schema 一致（content_hash 与 content_type 已删）
SEARCH_OUTPUT_FIELDS = ["chunk_id", "content", "title", "parent_title",
                        "file_title", "destination", "chunk_type"]


class VectorSearchNode(BaseNode):
    """向量检索节点：每子查询一次独立稠密 search()"""

    name = "vector_search_node"

    # 参数化属性（n03 稀疏检索继承本类，仅覆盖这四项）
    hits_state_key = "dense_hits"        # 写入 state 的键
    anns_field = "dense_vector"          # 检索的向量字段
    metric_type = "COSINE"               # 与该字段入库索引一致
    vector_key = "dense"                 # generate_hybrid_embeddings 返回的键

    def process(self, state: QueryGraphState) -> Union[QueryGraphState, Dict[str, Any]]:
        # 1. 取子查询
        sub_queries = state.get("sub_queries") or []
        if not sub_queries:
            self.logger.warning("sub_queries 为空，跳过检索")
            return {self.hits_state_key: []}

        # 2. 获取嵌入模型 & milvus 客户端
        embedding_model = get_beg_m3_embedding_model()
        milvus_client = get_milvus_client()
        if embedding_model is None or milvus_client is None:
            self.logger.error("嵌入模型或 Milvus 客户端获取失败，检索路置空")
            return {self.hits_state_key: [[] for _ in sub_queries]}

        # 3. 一次 batch 嵌入全部子查询
        queries = [str(sq.get("query") or "") for sq in sub_queries if isinstance(sq, dict) and sq.get("query")]
        if not queries:
            return {self.hits_state_key: [[] for _ in sub_queries]}
        embs = generate_hybrid_embeddings(embedding_model, queries)
        if not embs:
            self.logger.error("批量嵌入生成失败，检索路置空")
            return {self.hits_state_key: [[] for _ in sub_queries]}

        # 4. 逐子查询独立 search
        hits_list: List[List[Dict[str, Any]]] = []
        for idx, sq in enumerate(sub_queries):
            query_text = str(sq.get("query") or "") if isinstance(sq, dict) else ""
            destinations = sq.get("destinations") if isinstance(sq, dict) else None
            if not query_text or idx >= len(embs.get(self.vector_key) or []):
                hits_list.append([])
                continue
            try:
                res = self._search_one(
                    milvus_client,
                    data=[embs[self.vector_key][idx]],
                    filt=self._destination_filter(destinations),
                )
                # MilvusClient.search 返回嵌套列表 [[hit, ...]]（每查询向量一组），取本子查询组；
                # 兼容扁平返回（防御）
                raw_hits = res[0] if res and isinstance(res[0], list) else (res or [])
                hits_list.append(self._normalize_hits(raw_hits, idx))
                self.logger.info(f"子查询{idx} {self.anns_field} 检索命中 {len(hits_list[-1])} 条")
            except Exception as e:
                self.logger.error(f"子查询{idx} {self.anns_field} 检索失败：{e}")
                hits_list.append([])  # 单路失败不中断

        # 5. 更新 state
        return {self.hits_state_key: hits_list}

    # ==================== Milvus 检索 ====================

    def _search_one(self, milvus_client, data: list, filt: Optional[str]) -> list:
        """单子查询单字段独立 search（官方参数名 filter，非 expr）。"""
        return milvus_client.search(
            collection_name=self.config.chunks_collection,
            data=data,
            anns_field=self.anns_field,
            search_params={"metric_type": self.metric_type},
            filter=filt,
            limit=self.config.retrieve_top_k,
            output_fields=SEARCH_OUTPUT_FIELDS,
        )

    def _destination_filter(self, cities) -> Optional[str]:
        """destination in ["城市", "UNKNOWN"]；无城市（防御）→ None 不带 filter 全库检索。"""
        vals = [str(c).strip() for c in (cities or []) if str(c).strip()]
        if not vals:
            return None
        vals = list(dict.fromkeys(vals + ["UNKNOWN"]))
        quoted = ", ".join(f'"{v}"' for v in vals)
        return f"destination in [{quoted}]"

    def _normalize_hits(self, raw_hits, sub_query_idx: int) -> List[Dict[str, Any]]:
        """统一命中结构：[{chunk_id, distance, sub_query_idx, entity}, ...]。"""
        normalized = []
        for hit in (raw_hits or []):
            if not isinstance(hit, dict):
                continue
            entity = hit.get("entity") or {}
            chunk_id = entity.get("chunk_id") or hit.get("id")
            normalized.append({
                "chunk_id": chunk_id,
                "distance": hit.get("distance"),
                "sub_query_idx": sub_query_idx,
                "entity": entity,
            })
        return normalized


if __name__ == '__main__':
    from agent.query_process.base import setup_logging
    import json

    setup_logging()

    print("=" * 60)
    print("开始测试: 向量检索节点 (VectorSearchNode)")
    print("=" * 60)

    mock_state = {
        "sub_queries": [
            {"query": "大理3天旅游行程规划", "destinations": ["大理"]},
            {"query": "大理必吃美食", "destinations": ["大理"]},
        ],
    }

    node = VectorSearchNode()
    result = node.process(mock_state)

    for i, hits in enumerate(result.get("dense_hits", [])):
        print(f"\n【子查询 {i}】命中 {len(hits)} 条")
        for h in hits[:3]:
            print(json.dumps(
                {"chunk_id": h.get("chunk_id"), "distance": h.get("distance"),
                 "destination": (h.get("entity") or {}).get("destination")},
                ensure_ascii=False))
