"""
批量嵌入节点（n06）—— 旅游知识库版

设计规格（与用户共同确认）：
- 按 embedding_batch_size（16）分批嵌入
- 嵌入输入 = chunk content 原样（目的地/标题已由 n05 拼入 content 首行，本节点不再拼接）
- BGE-M3 产出稠密向量（1024 维）+ 稀疏向量（{token_id: weight} 字典）
- 保底：整批失败重试 embedding_retry_times（2）次 → 仍失败降级单条逐个嵌入
       → 单条仍失败的 chunk 标记 _skip + 日志落地（n07 过滤并记日志，不阻塞流水线）
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.import_process.base import BaseNode, setup_logging
from agent.import_process.state import ImportGraphState
from conf.config import get_config
from utils.bge_m3_embedding_util import get_beg_m3_embedding_model


class BgeEmbeddingChunksNode(BaseNode):
    """批量向量化节点：chunks → 注入 dense/sparse 向量（含三级重试降级）"""

    name = "bge_embedding_chunks_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 1. 参数校验
        chunks, config = self._validate_get_inputs(state)

        # 2. 分批嵌入
        batch_size = config.embedding_batch_size
        total = len(chunks)
        skipped = 0
        for i in range(0, total, batch_size):
            batch = chunks[i:i + batch_size]
            skipped += self._process_batch(batch, i, total, config)

        # 3. 更新 state
        state["chunks"] = chunks
        if skipped:
            self.logger.warning(f"共 {skipped} 个 chunk 嵌入失败标记 skip（n07 将过滤）")
        self.logger.info(f"批量嵌入完成：共 {total} 块，成功 {total - skipped} 块")
        return state

    # ==================== 参数校验 ====================

    def _validate_get_inputs(self, state: ImportGraphState) -> Tuple[List[Dict[str, Any]], Any]:
        config = get_config()
        self.log_step("step1", "参数校验")
        chunks = state.get("chunks")
        if not chunks or not isinstance(chunks, list):
            raise ValueError(f"[{self.name}] chunks 为空或无效", self.name)
        self.logger.info(f"待嵌入块数：{len(chunks)}，批次大小：{config.embedding_batch_size}")
        return chunks, config

    # ==================== 批处理 ====================

    def _process_batch(self, batch: List[Dict[str, Any]], start_index: int, total: int, config) -> int:
        """处理一个批次，返回本批 skip 数。"""
        self.log_step("step2", f"批次 {start_index + 1}-{start_index + len(batch)}/{total}")

        # 1. 构造嵌入输入：content 原样（目的地/标题已由 n05 拼入）
        contents = [chunk.get("content") or "" for chunk in batch]

        # 2. 获取嵌入模型
        model = get_beg_m3_embedding_model()
        if model is None:
            self.logger.warning("BGE-M3 模型未加载，本批全部标记 skip")
            for chunk in batch:
                chunk["_skip"] = True
            return len(batch)

        # 3. 嵌入（整批重试 → 降级单条）
        results = self._encode_with_fallback(model, batch, contents, config)

        # 4. 注入向量 / 标记 skip
        skipped = 0
        for chunk, result in zip(batch, results):
            if result is None:
                chunk["_skip"] = True
                skipped += 1
            else:
                dense, sparse = result
                chunk["dense_vector"] = dense
                chunk["sparse_vector"] = sparse
        return skipped

    # ==================== 嵌入（含三级降级） ====================

    def _encode_with_fallback(self, model, batch: List[Dict[str, Any]],
                              contents: List[str], config) -> List[Optional[Tuple[list, dict]]]:
        """嵌入：整批重试 → 仍失败降级单条逐个。返回与 contents 等长的列表，None 表示该条失败。"""
        # 1. 整批重试
        results = self._encode_batch_retry(model, contents, config.embedding_retry_times)
        if results is not None:
            return results

        # 2. 降级单条逐个
        self.logger.warning(f"整批嵌入失败，降级为单条逐个嵌入（{len(contents)} 条）")
        single_results: List[Optional[Tuple[list, dict]]] = []
        for idx, content in enumerate(contents):
            one = self._encode_batch_retry(model, [content], config.embedding_retry_times)
            if one is not None:
                single_results.append(one[0])
            else:
                single_results.append(None)
                chunk = batch[idx] if idx < len(batch) else {}
                self.logger.warning(
                    f"单条嵌入失败标记 skip: file_title={chunk.get('file_title', '')}, "
                    f"title={chunk.get('title', '')}, part={chunk.get('part', '')}, "
                    f"content={content[:40]}..."
                )
        return single_results

    def _encode_batch_retry(self, model, contents: List[str], retry_times: int) -> Optional[List[Tuple[list, dict]]]:
        """整批嵌入，失败重试 retry_times 次。成功返回 [(dense, sparse), ...]，全失败返回 None。"""
        last_err = None
        for attempt in range(1, retry_times + 1):
            try:
                result = model.encode_documents(contents)
                return [self._extract_one(result, i) for i in range(len(contents))]
            except Exception as e:
                last_err = e
                self.logger.warning(f"批量嵌入失败（第 {attempt}/{retry_times} 次，{len(contents)} 条）：{e}")
        self.logger.error(f"批量嵌入重试 {retry_times} 次仍失败：{last_err}")
        return None

    @staticmethod
    def _extract_one(embedding_result, index: int) -> Tuple[list, dict]:
        """从 BGE-M3 输出中提取第 index 条的 (dense_list, sparse_dict)。"""
        dense = embedding_result["dense"][index].tolist()
        csr = embedding_result["sparse"]
        start, end = csr.indptr[index], csr.indptr[index + 1]
        token_ids = csr.indices[start:end].tolist()
        weights = csr.data[start:end].tolist()
        sparse = dict(zip(token_ids, weights))
        return dense, sparse


############ 测试 ###############
if __name__ == "__main__":
    setup_logging()
    node = BgeEmbeddingChunksNode()

    # 构造样例 chunks（模拟 n04/n05 产出：destination 已拼入 content 首行，UNKNOWN 不拼）
    state = {
        "chunks": [
            {"content": "北京\n北京是中国的首都，故宫长城闻名遐迩。", "destination": "北京"},
            {"content": "上海\n上海外滩夜景迷人。", "destination": "上海"},
            {"content": "某文档无目的地信息。", "destination": "UNKNOWN"},
            {"content": "丽江\n丽江古城是世界文化遗产。", "destination": "丽江"},
        ]
    }
    result = node.process(state)
    print("\n=== 嵌入结果 ===")
    for i, c in enumerate(result["chunks"]):
        has_dense = "dense_vector" in c
        skip = c.get("_skip", False)
        print(f"  chunk {i + 1}: skip={skip} has_vector={has_dense} "
              f"destination={c.get('destination')}")
