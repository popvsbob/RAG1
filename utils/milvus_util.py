import os
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

from dotenv import load_dotenv

load_dotenv()

from typing import Optional
from pymilvus import MilvusClient
milvus_client: Optional[MilvusClient] = None


def get_milvus_client() -> Optional[MilvusClient]:
    global milvus_client

    # 1.判断
    if milvus_client is not None:
        return milvus_client

    # 2. 获取参数
    try:
        milvus_uri = os.getenv('MILVUS_URL', '')  # 未配置时创建失败走 except 降级返回 None

        # 3. 定义MilVusClient对象
        milvus_client = MilvusClient(
            uri=milvus_uri
        )

        return milvus_client
    except Exception as e:
        logger.error(f"MilVus客户端创建失败:{str(e)}")
        return None



# ------------------------------------------------------------------
# 混合检索（v2 已废弃库内融合：改为 n02 稠密 / n03 稀疏各自独立 search()，
# 应用层 RRF 融合见 agent/query_process/node/n05_rrf_node.py；
# create_hybrid_search_requests / execute_hybrid_search_query 已随 v2 删除）
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# 标量元数据查询
# ------------------------------------------------------------------
# 注：check_content_hash_exists（幂等检查）已随幂等模块整体删除


def fetch_chunks_by_chunk_ids(
    collection_name: str,
    chunk_ids,
    *,
    output_fields=None,
    batch_size: int = 100,
):
    """
    通过 chunk_id（主键）批量查询切片字段
    返回：List[dict]，元素为 Milvus entity（字段字典）。
    """
    client = get_milvus_client()
    if not collection_name:
        return []
    if output_fields is None:
        # 默认返回字段需与 collection schema 保持一致（v2：item_name 已改 destination）
        output_fields = ["chunk_id", "content", "title", "parent_title", "file_title", "destination"]


    results = []
    # 分批，避免一次性过大
    for i in range(0, len(chunk_ids), batch_size):
        batch = chunk_ids[i : i + batch_size]
        #  get（主键直取）
        try:
            got = client.get(collection_name=collection_name, ids=batch, output_fields=output_fields)
            if got:
                results.extend(got)
            continue
        except Exception as e:
            logger.error(f"Milvus get() 查询失败: {e}")

    return results
