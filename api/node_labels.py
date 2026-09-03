"""节点名 → 中文进度文案 映射表（查询侧 + 导入侧共用）。

查询侧 status 事件的 node 取 BaseNode.name（与图节点 key 一致）：
    intent_recognition_node / vector_search_node / keyword_search_node / mcp_node /
    rrf_node / rerank_node / answer_output_node
    （虚节点 multi_search / join 为 lambda，不产生 status 事件，映射可缺省）

导入侧 graph.stream() 产出的事件 key 为 add_node 的 key：
    entry_node / pdf_to_md_node / md_img_node / document_split_node /
    destination_rec_node / bge_embedding_node / import_milvus_node

未知节点回退为"处理中"，保证前端进度文案永不缺失。
"""

# 查询侧节点文案
QUERY_NODE_LABELS = {
    "intent_recognition_node": "意图识别",
    "vector_search_node": "向量检索",
    "keyword_search_node": "关键词检索",
    "mcp_node": "联网搜索",
    "rrf_node": "结果融合",
    "rerank_node": "相关性精排",
    "answer_output_node": "答案生成",
    # 虚节点（通常不触发，防御性覆盖）
    "multi_search": "发起检索",
    "join": "结果汇合",
}

# 导入侧节点文案（基于图节点 key）
IMPORT_NODE_LABELS = {
    "entry_node": "准备导入",
    "pdf_to_md_node": "文档解析",
    "md_img_node": "图片识别",
    "document_split_node": "内容切分",
    "destination_rec_node": "目的地识别",
    "bge_embedding_node": "向量化",
    "import_milvus_node": "写入知识库",
}

# 导入图总节点数（用于进度估算；MD 直入等短路径实际节点更少，进度按事件数实时计算并封顶 1.0）
IMPORT_TOTAL_NODES = len(IMPORT_NODE_LABELS)


def query_node_label(node_name: str) -> str:
    """查询侧节点 → 中文进度文案（未知回退"处理中"）。"""
    return QUERY_NODE_LABELS.get(node_name, "处理中")


def import_node_label(node_name: str) -> str:
    """导入侧节点 → 中文进度文案（未知回退"处理中"）。"""
    return IMPORT_NODE_LABELS.get(node_name, "处理中")
