# agent 工作流说明

节点文件以 `n01` ~ `n07` 编号，序号即执行顺序。每个流程含 `base.py`（节点基类）、`state.py`（状态定义）、`main_graph.py`（图编排）。

两个流程均已改造为旅游领域 v2（计量 token、目的地单筛选、无幂等/无 HyDE/无内容类型）。

## 导入流程（import_process）

```
n01_entry_node            入口：检测文件类型（.pdf / .docx / .md / .xlsx / .csv）
n02_pdf_to_md_node        文档转 Markdown（PDF 走 MinerU 指数退避轮询；xlsx/csv 用 pandas
                          按表头逐行转陈述句；docx 走 markitdown）
n03_md_img_node           Markdown 图片处理：VLM 串行生成摘要 + 上传 MinIO；
                          图片缺失/摘要失败用占位符替换，不阻断
n04_document_split_node   文档切分：BGE-M3 tokenizer 计 token，总预算 1000（标题注入+正文）、
                          overlap 100、短块合并、代码块原子保护
n05_destination_recognition_node  LLM 识别目的地（单值，缺失存 UNKNOWN），
                                  并将目的地拼进每个 chunk 首行
n06_bge_embedding_chunks_node   BGE-M3 向量化（稠密 1024 维 + 词表级稀疏）；
                                单条失败跳过坏块
n07_import_milvus_node    写入 Milvus（标量字段：content/title/parent_title/
                          file_title/destination/chunk_type）
```

路由：entry 判断文件类型分流转 MD；PDF/docx/xlsx/csv 走 n02，MD 直接进 n03。
无幂等检查（重复导入会重复入库）；schema 变更需 `COLLECTION_REBUILD=true` 重建集合。

## 查询流程（query_process）

```
n01_intent_recognition_node  入口：2B 模型一次 JSON 出改写/意图/参数delta/子查询/反问；
                             槽位参数每轮合并落库（MongoDB chat_session）；
                             闲聊触发 27B 第二次调用判断是否联网
n02_vector_search_node       稠密检索：每子查询独立 search()，BGE-M3 稠密向量，
                             filter=destination in [城市, "UNKNOWN"]，limit=30
n03_keyword_search_node      稀疏检索：继承 n02，词表级稀疏向量 + IP 度量
n04_web_search_node          MCP 节点：百炼 WebSearch 联网（qa 一律联网；planning 附加
                             门票/政策/人流关键词）+ Amap 天气（仅 planning 有目的地时）；
                             结果不进融合精排，独立上下文直达 n07
n05_rrf_node                 RRF 融合稠密+稀疏（chunk_id 去重，多路共识统计）
n06_rerank_node              BGE reranker 精排：断崖截断 + top_n 硬截，
                             模型失败按 rrf_score 保底
n07_answer_output_node       组装提示词（本地编号 [n] + web 接续 + 天气区块）→ LLM 生成
                             带引用答案 → 写会话历史（chat_message）
```

```
intent_recognition_node (n01)
        │ route_after_intent
        ├── 反问透传 ─────────────────────────────────────────┐
        ├── 闲聊且无需联网 ───────────────────────────────────┤
        ├── 闲聊且需联网 ──> mcp_node ─ route_after_mcp ──────┤  绕行 join/rrf/rerank
        └── planning / qa ──> multi_search(虚) ─┬─ n02 稠密 ─┐
                                                ├─ n03 稀疏 ─┤→ join(虚) → n05 → n06 → n07
                                                └─ n04 MCP ──┘
```

- 双模型：qwen3.5-2B（意图识别）/ qwen3.5-27B（答案生成），OpenAI 兼容 serving（`local_llm_base_url`）
- 每子查询独立检索、独立融合、独立联网；多主题问题分解为最多 3 个子查询
- 闲聊联网路径不经过 join/rrf/rerank（无本地检索，避免空跑）

## 离线冒烟测试

- `query_process/smoke_test_v2.py`：检索侧 v2 全桩测试（54 例，含 5 场景 E2E 图级测试）
- 导入流程暂无独立冒烟脚本（v2 改造时以逐节点 `__main__` 自测块验证；如需可参照检索侧脚本补齐）

全部外部依赖（LLM/Milvus/嵌入/Rerank/MongoDB/MCP）打桩，不出网、不依赖本地模型与中间件：

```bash
python agent/query_process/smoke_test_v2.py
```
