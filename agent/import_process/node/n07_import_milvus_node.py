"""
入库节点（n07）—— 旅游知识库版

设计规格（与用户共同确认）：
- 集合 schema：主键 chunk_id(auto_id) + 双向量(dense/sparse) + 6 个标量字段
  标量：content / title / parent_title / file_title / destination / chunk_type
  （content_hash 与 content_type 已删除；item_name 更名为 destination）
- 索引：稠密 AUTOINDEX + COSINE；稀疏 SPARSE_INVERTED_INDEX + IP
- 增量入库：collection_rebuild 默认 False（集合存在则复用），env COLLECTION_REBUILD=true 时重建
  ⚠️ schema 变更后首次部署需重建一次并全量重导
- 插入：分批插入（每批 1000 条），逐批回填 chunk_id 到 chunk，更新 state
- 保底（校验放宽）：
  · 缺向量或 _skip=True 的 chunk → 过滤 + 日志记录（文件名、title、part），其余照常入库
  · 全部 chunk 无效 → 抛异常中断
  · Milvus 连接失败 → 抛异常中断

架构：门面 + 建造者模式
  ImportMilvusNode（门面）= 数据校验 + ensure 集合 + insert + 回填
  _MilvusSchemaBuilder / _MilvusIndexBuilder / _MilvusInserter（建造者）
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pymilvus import DataType, MilvusClient
from pymilvus.orm.schema import CollectionSchema

from agent.import_process.base import BaseNode, T, setup_logging
from agent.import_process.state import ImportGraphState
from conf.config import get_config
from utils.milvus_util import get_milvus_client

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# 分批插入批大小（审阅点 R7-1）
_INSERT_BATCH_SIZE = 1000


# ==================== 标量字段规格 ====================
@dataclass(frozen=True)
class ScalarFieldSpec:
    field_name: str
    datatype: DataType
    max_length: Optional[int] = None


# 6 个标量字段（item_name→destination 改名；content_type 与 content_hash 已删除）
# enable_dynamic_field=True 仍保留，用于 part 等额外字段的动态写入
_SCALAR_FIELDS: Sequence[ScalarFieldSpec] = (
    ScalarFieldSpec(field_name="content", datatype=DataType.VARCHAR, max_length=65535),
    ScalarFieldSpec(field_name="title", datatype=DataType.VARCHAR, max_length=65535),
    ScalarFieldSpec(field_name="parent_title", datatype=DataType.VARCHAR, max_length=65535),
    ScalarFieldSpec(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535),
    ScalarFieldSpec(field_name="destination", datatype=DataType.VARCHAR, max_length=65535),
    ScalarFieldSpec(field_name="chunk_type", datatype=DataType.VARCHAR, max_length=32),
)


# ==================== Schema 建造者 ====================
class _MilvusSchemaBuilder:
    """构建集合 schema：主键 + 双向量 + 标量字段"""

    @staticmethod
    def build(client: MilvusClient, dim: int) -> CollectionSchema:
        logger.info("开始构建 schema...")
        schema = client.create_schema(enable_dynamic_field=True)

        # 主键（auto_id）
        schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)

        # 双向量
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        # 标量字段
        for spec in _SCALAR_FIELDS:
            kwargs: Dict[str, Any] = {"field_name": spec.field_name, "datatype": spec.datatype}
            if spec.max_length is not None:
                kwargs["max_length"] = spec.max_length
            schema.add_field(**kwargs)

        logger.info(f"schema 构建完成（{len(_SCALAR_FIELDS)} 个标量字段）")
        return schema


# ==================== 索引建造者 ====================
class _MilvusIndexBuilder:
    """构建向量索引：稠密 AUTOINDEX+COSINE / 稀疏 SPARSE_INVERTED_INDEX+IP"""

    @staticmethod
    def build(client: MilvusClient, collection_name: str):
        logger.info(f"开始构建集合 {collection_name} 索引...")
        index = client.prepare_index_params(collection_name=collection_name)

        index.add_index(
            field_name="dense_vector", index_name="dense_vector_index",
            index_type="AUTOINDEX", metric_type="COSINE",
        )
        index.add_index(
            field_name="sparse_vector", index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX", metric_type="IP",
        )

        logger.info(f"集合 {collection_name} 索引构建完成")
        return index


# ==================== 插入器 ====================
class _MilvusInserter:
    """分批插入数据并回填 chunk_id（每批 _INSERT_BATCH_SIZE 条）"""

    def __init__(self, client: MilvusClient, collection_name: str):
        self._client = client
        self._collection_name = collection_name

    def insert(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        logger.info(f"开始分批插入 {len(chunks)} 块到 Milvus（每批 {_INSERT_BATCH_SIZE} 条）...")
        total_inserted = 0
        for i in range(0, len(chunks), _INSERT_BATCH_SIZE):
            batch = chunks[i:i + _INSERT_BATCH_SIZE]
            inserted_result = self._client.insert(collection_name=self._collection_name, data=batch)
            ids = inserted_result.get("ids")
            total_inserted += inserted_result.get("insert_count", 0)

            # 回填 chunk_id（与该批 chunk 顺序对齐）
            for chunk, cid in zip(batch, ids):
                chunk["chunk_id"] = cid
            logger.info(f"  批次 {i + 1}-{i + len(batch)} 插入完成（{inserted_result.get('insert_count')} 条）")

        logger.info(f"完成插入 {total_inserted} 条，已回填 chunk_id")
        return chunks


# ==================== 入库节点（门面） ====================
class ImportMilvusNode(BaseNode):
    name = "import_milvus_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 1. 校验（放宽模式：过滤缺向量/标记块 + 日志，全部无效才报错）
        valid_chunks, all_chunks, dim, config = self._validate_get_inputs(state)

        # 2. Milvus 连接（连不上报错中断）
        milvus_client = get_milvus_client()
        if milvus_client is None:
            raise RuntimeError(f"[{self.name}] Milvus 连接失败，入库中断")

        # 3. 确保集合存在（增量复用 / 按开关重建）
        collection = config.chunks_collection
        self._ensure_has_collection(milvus_client, collection, dim)

        # 4. 分批插入有效块 + 回填 chunk_id
        inserter = _MilvusInserter(client=milvus_client, collection_name=collection)
        inserter.insert(chunks=valid_chunks)

        # 5. 更新 state（保留完整列表：有效块带 chunk_id，被过滤块保留 _skip 标记与日志痕迹）
        state["chunks"] = all_chunks
        self.logger.info(f"入库完成：{len(valid_chunks)}/{len(all_chunks)} 块 → {collection}")
        return state

    # ==================== 校验（放宽模式） ====================

    def _validate_get_inputs(self, state: ImportGraphState):
        """校验放宽：缺向量或 _skip=True 的 chunk 过滤 + 日志记录，其余照常入库；
        全部无效时才报错中断。"""
        self.log_step("step1", "参数校验（放宽：过滤标记块 + 日志）")
        config = get_config()

        chunks = state.get("chunks")
        if not chunks:
            raise ValueError(f"[{self.name}] 待入库 chunks 不存在", self.name)

        valid = [c for c in chunks
                 if isinstance(c, dict) and c.get("dense_vector") and c.get("sparse_vector")
                 and not c.get("_skip")]
        dropped = len(chunks) - len(valid)
        if dropped > 0:
            dropped_preview = [
                f"#{i}:{str(c.get('title', ''))[:20]}(part={c.get('part', '')})"
                for i, c in enumerate(chunks) if not (isinstance(c, dict) and c.get("dense_vector")
                                                      and c.get("sparse_vector") and not c.get("_skip"))
            ][:5]
            self.logger.warning(
                f"过滤 {dropped}/{len(chunks)} 个无效块（缺向量或 _skip 标记）: "
                f"file_name={state.get('file_name', '')}, 示例: {'; '.join(dropped_preview)}"
            )
        if not valid:
            raise ValueError(
                f"[{self.name}] 全部 {len(chunks)} 块缺向量，导入失败: "
                f"file_name={state.get('file_name', '')}"
            )

        dim = len(valid[0]["dense_vector"])
        self.logger.info(f"有效入库块：{len(valid)}/{len(chunks)}，向量维度：{dim}")
        return valid, chunks, dim, config

    # ==================== 集合管理（增量优先） ====================

    def _ensure_has_collection(self, milvus_client: MilvusClient, collection_name: str, dim: int):
        """确保集合存在。collection_rebuild=True 时先 drop 再建（schema 变更一次性触发）。"""
        self.log_step("step2", f"准备集合 {collection_name}")

        # 按开关决定是否重建
        if self.config.collection_rebuild and milvus_client.has_collection(collection_name=collection_name):
            self.logger.info(f"COLLECTION_REBUILD=true，删除旧集合 {collection_name}")
            milvus_client.drop_collection(collection_name=collection_name)

        # 集合已存在 → 增量复用
        if milvus_client.has_collection(collection_name=collection_name):
            self.logger.info(f"集合 {collection_name} 已存在（增量复用）")
            return

        # 集合不存在 → 创建 schema + 索引 + 集合
        self.logger.info(f"集合 {collection_name} 不存在，开始创建")
        schema = _MilvusSchemaBuilder.build(milvus_client, dim)
        index = _MilvusIndexBuilder.build(milvus_client, collection_name)
        milvus_client.create_collection(
            collection_name=collection_name, schema=schema, index_params=index
        )
        self.logger.info(f"集合 {collection_name} 创建成功")


############ 测试 ###############
def _cli_main() -> None:
    setup_logging()
    temp_dir = Path(r"./temp-files")
    input_path = temp_dir / "chunks_vector.json"

    if not input_path.exists():
        logger.error(f"找不到输入文件: {input_path}")
        return

    with open(input_path, "r", encoding="utf-8") as fh:
        content = json.load(fh)

    state: ImportGraphState = {"chunks": content.get("chunks", [])}
    import_milvus = ImportMilvusNode()
    result_state = import_milvus.process(state)

    with open(temp_dir / "chunks_vector_ids.json", "w", encoding="utf-8") as fh:
        json.dump(result_state, fh, ensure_ascii=False, indent=4)
    logger.info("备份完成")


if __name__ == "__main__":
    _cli_main()
