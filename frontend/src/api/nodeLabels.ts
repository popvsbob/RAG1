/**
 * 查询侧节点 → 中文进度文案（与后端 api/node_labels.py 的 QUERY_NODE_LABELS 对齐）
 *
 * SSE status 事件的 node 为 BaseNode.name，后端不翻译，前端负责映射展示；
 * 未知节点回退"处理中"，保证进度文案永不缺失。
 */
const QUERY_NODE_LABELS: Record<string, string> = {
  intent_recognition_node: '意图识别',
  vector_search_node: '向量检索',
  keyword_search_node: '关键词检索',
  mcp_node: '联网搜索',
  rrf_node: '结果融合',
  rerank_node: '相关性精排',
  answer_output_node: '答案生成',
  // 虚节点（通常不触发，防御性覆盖）
  multi_search: '发起检索',
  join: '结果汇合',
}

export function queryNodeLabel(node: string): string {
  return QUERY_NODE_LABELS[node] ?? '处理中'
}
