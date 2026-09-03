# Trip RAG — 旅游知识库智能问答系统

基于 **LangGraph** 构建的旅游领域知识库问答系统（RAG），由**文档导入链路**与**智能问答链路**两条流水线组成：前者将多种格式文档（PDF / Word / Excel / CSV）自动解析、切分、向量化入库；后者基于 Milvus 向量检索 + 多路召回 + 重排，为用户提供带引用来源的旅游问答服务。系统另内置基于 **RAGAS** 的检索质量评估模块。

> **本项目定位**：由产品知识库 RAG 系统迁移至旅游领域，覆盖「文档入库 → 多路检索 → 答案生成」全流程，可作为旅游 / 本地生活知识库问答系统的参考实现。

---

## 🚀 项目简介

Trip RAG 是面向旅游领域的**检索增强生成（RAG）问答系统**，以 **LangGraph** 为编排框架，将问答流程拆分为可复现、可观测的节点图。

系统围绕两条核心流水线展开：

1. **导入链路（Import Process）**：将旅游知识文档（PDF / docx / xlsx / csv）解析、切分、识别目的地、向量化后写入 Milvus，形成可检索的知识库。
2. **查询链路（Query Process）**：用户提问后先做意图识别，再经「稠密向量检索 + 关键词检索 + 联网搜索」多路召回，RRF 融合、BGE 重排，最终由大模型生成带引用来源的答案。

此外，系统提供 **HTTP API 层**与 **Vue3 前端界面**，并内置基于 **RAGAS** 的离线评估模块，用于量化检索与生成质量。

---

## ✨ 核心功能

| 功能 | 说明 |
| --- | --- |
| 📥 **多格式文档导入** | 支持 PDF（MinerU 解析）、Word（MarkItDown + 图片插件）、Excel / CSV（按表头逐行转陈述句） |
| 🖼 **图片内容理解** | 文档中的图片经 VLM 生成摘要后一并入库 |
| 📍 **目的地识别** | 自动识别文档/切块所属旅游目的地，作为检索过滤标签 |
| 🔀 **多路召回** | 稠密向量（BGE-M3）+ 稀疏关键词 + 联网搜索三路并行检索 |
| ⚖️ **RRF 融合 + 重排** | 多路结果经 RRF 融合，再由 BGE-Reranker 精排 |
| 🧠 **意图识别** | 区分「问答 / 规划 / 反问 / 闲聊」，闲聊自动决定是否联网 |
| 🔗 **答案带引用** | 行内 [n] 编号 + 文末参考来源（本地文档 / 联网来源） |
| 🖥 **Web 界面** | Vue3 + Element Plus，支持多会话、SSE 流式回答、知识库上传 |
| 📊 **RAGAS 评估** | 离线跑批评估 faithfulness / answer_relevancy / context_precision / context_recall |

---

## 🔄 系统流程

### 1. 文档导入链路

```
上传文档
   │
   ▼
n01 入口 ──► n02 解析（PDF→MinerU / docx→markitdown / xlsx→pandas）
   │               │
   │               ▼
   │         n03 图片 VLM 摘要
   │               │
   │               ▼
   │         n04 文本切分
   │               │
   │               ▼
   │         n05 目的地识别
   │               │
   │               ▼
   │         n06 BGE-M3 向量化
   │               │
   │               ▼
   └────────► n07 写入 Milvus（含 title / destination / chunk_type 标量字段）
```

### 2. 智能问答链路

```
用户提问
   │
   ▼
n01 意图识别（本地 2B：改写/意图/参数/子查询/反问）
   │
   ├── 反问 / 闲聊直答 ──────────────────────────► n07 答案生成
   │
   ├── 闲聊且需联网 ──► n04 联网搜索（WebSearch/天气 MCP）──► n07（独立上下文）
   │
   └── 问答 / 规划
         │
         ├─ n02 稠密向量检索（Milvus + BGE-M3）
         ├─ n03 稀疏关键词检索
         └─ n04 联网搜索（百炼 MCP）
              │
              ▼
         n05 RRF 融合 ──► n06 BGE-Reranker 重排 ──► n07 答案生成（带引用）
```

---

## 🏗 系统架构

```
┌──────────────────────────────────────────────────────────────┐
│                        前端 (Vue3 + Vite)                      │
│    侧边栏 + 聊天视图 + 知识库视图 + Pinia + Vue Router          │
│                  (axios / SSE 流式)                            │
└──────────────────────────────┬───────────────────────────────┘
                               │  HTTP /api  +  SSE 事件流
┌──────────────────────────────▼───────────────────────────────┐
│                      后端 API 层 (FastAPI :8200)               │
│   /api/chat · /api/sessions · /api/knowledge · /api/health     │
│   SSE 流式(状态/片段/完成/心跳) · 异步导入任务+轮询              │
└───────────────┬───────────────────────────────┬───────────────┘
                │                               │
   ┌────────────▼───────────┐      ┌────────────▼────────────┐
   │ 导入链路 (LangGraph)    │      │ 查询链路 (LangGraph)      │
   │ import_process n01-n07  │      │ query_process n01-n07    │
   │ 解析/切分/识别/嵌入/入库 │      │ 意图/多路召回/RRF/重排/生成│
   └───────┬───────┬────────┘      └───────┬───────┬─────────┘
           │       │                      │       │
   ┌───────▼──┐ ┌──▼───────┐      ┌───────▼──┐ ┌──▼────────┐
   │  Milvus  │ │ MinIO    │      │ 本地 2B   │ │ 本地 9B   │
   │ 向量存储 │ │ 对象存储 │         │ 意图识别  │ │ 答案生成  │
   └──────────┘ └──────────┘      └──────────┘ └───────────┘
```

## 📁 项目结构

```
trip_rag/
├── agent/                          # LangGraph 流水线
│   ├── import_process/             # 导入链路（main_graph + node + state）
│   │   ├── node/                   #   n01 入口 → n07 Milvus 入库
│   │   ├── main_graph.py           #   图编排
│   │   └── state.py                #   状态定义
│   └── query_process/              # 查询链路（main_graph + node + state）
│       ├── node/                   #   n01 意图 → n07 答案生成
│       ├── main_graph.py           #   图编排（含三路并行/分支路由）
│       └── state.py                #   状态定义
├── api/                            # FastAPI 接口层
│   ├── main.py                     #   应用入口（端口 8200，SSE + REST）
│   ├── routes/
│   │   ├── chat.py                 #   /api/chat（SSE 流式问答）
│   │   ├── sessions.py             #   /api/sessions（会话管理）
│   │   └── knowledge.py            #   /api/knowledge（上传/任务反馈）
│   ├── deps.py                     #   公共依赖注入
│   ├── sse_util.py                 #   SSE 格式化
│   ├── task_manager.py             #   导入异步任务 + 轮询
│   └── node_labels.py              #   导入节点中文标签（进度反馈）
├── conf/
│   ├── config.py                   # 全局配置（env 驱动）
│   └── prompts/                    # 提示词（YAML 文件，改提示词无需动代码）
│       ├── query_prompts.yaml      #   查询链路提示词
│       ├── import_prompts.yaml     #   导入链路提示词
│       └── loader.py               #   YAML 加载器（lru_cache）
├── eval/                           # RAGAS 离线评估模块（隔离安装，见 requirements-eval.txt）
│   ├── main.py                     #   CLI 入口（offline / online / dry-run）
│   ├── judge.py                    #   教师 LLM / embedding（云端或本地）
│   ├── metrics.py                  #   指标构造（faithfulness / answer_relevancy / context_*）
│   ├── evaluator.py                #   asyncio 跑批打分编排
│   ├── runner.py                   #   online 模式采集真实链路上下文
│   ├── context_extract.py          #   n07 实际入 prompt 上下文解析
│   ├── dataset_loader.py           #   测试集加载（JSONL）
│   ├── report.py                   #   四件套报告产出
│   ├── config_eval.py              #   评估配置（env 驱动）
│   ├── _ragas_compat.py            #   ragas 0.4.3 与 langchain 1.x 兼容 shim
│   ├── requirements-eval.txt       #   评估依赖（独立 venv 安装，规避与主流程 openai 冲突）
│   └── datasets/                   #   评估测试集（JSONL，需自备，不入库）
├── frontend/                       # Vue3 前端
│   └── src/
│       ├── api/                    #   HTTP(http/chat/session/knowledge) / SSE(sse) / types
│       ├── components/             #   MessageBubble / Sidebar
│       ├── layouts/                #   AppLayout（整体布局）
│       ├── views/                  #   ChatView / KnowledgeView
│       ├── stores/                 #   Pinia（chat，session 持久化）
│       ├── router/                 #   路由
│       └── styles/                 #   全局样式
├── utils/                          # 基础设施
│   ├── llm_client_util.py          #   LLM 客户端
│   ├── milvus_util.py              #   Milvus 向量库
│   ├── minio_util.py               #   MinIO 对象存储
│   ├── mongo_history_util.py       #   Mongo 会话/消息历史
│   ├── bge_m3_embedding_util.py    #   BGE-M3 嵌入
│   ├── bge_rerank_util.py          #   BGE 重排
│   ├── stream_bus_util.py          #   全局事件总线（流式）
│   └── token_util.py / markdown_util.py
├── pyproject.toml                  # 依赖声明（uv，主依赖；eval 已隔离见 requirements-eval.txt）
├── .env.example                    # 环境变量模板（复制为 .env 使用）
├── .gitignore
└── README.md
```

---

## 🛠 技术栈

**后端**
- Python ≥ 3.12 · LangGraph ≥ 1.2.11 · FastAPI ≥ 0.115 · Uvicorn
- Milvus（向量库）· pymilvus · MinIO（对象存储）· pymongo
- BGE-M3（嵌入）· BGE-Reranker（重排）· FlagEmbedding
- OpenAI / LangChain · MinerU / MarkItDown（文档解析）
- MCP SDK（联网搜索 / 天气）· RAGAS（评估，可选）

**前端**
- Vue 3 · Vite 8 · TypeScript 6 · Element Plus · Pinia · Vue Router · axios

**模型**
- 意图识别：qwen3.5-2B（本地 serving）
- 答案生成 / 联网判断：qwen3.5-9B（本地 serving）
- 文档图片 VLM：qwen3-vl-flash（云端）
- 评估教师模型：GLM-4.7-Flash（云端，OpenAI 兼容，可换任意教师模型）

---

## ⚙️ 系统和环境配置

### 硬件/系统要求

- **操作系统**：Windows / Linux / macOS 均可
- **Python**：3.12+（推荐 3.12 / 3.13）
- **Node.js**：20.19+ 或 22.12+（Vite 8 的硬性要求，前端构建用）
- **显存**：本地 BGE 嵌入 / 重排建议 GPU（如 `cuda:1`），纯 CPU 可运行但较慢
- **本地大模型**：意图识别 2B + 答案生成 9B（可选，需本地 serving）

### 外部基础设施

| 组件 | 说明 |
| --- | --- |
| **Milvus** | 向量数据库（`http://<host>:19530`），需预先建好集合 |
| **MongoDB** | 会话/消息历史存储 |
| **MinIO** | 对象存储（文档/图片） |
| **DashScope（阿里云百炼）** | 云端 LLM / VLM / 嵌入（`compatible-mode` OpenAI 兼容端点） |
| **智谱 GLM** | RAGAS 评估教师模型（OpenAI 兼容端点） |
| **百炼 MCP** | 联网搜索 + 天气（n04 检索） |

---

## 📦 依赖安装

### 1. 后端（Python）

项目使用 `uv` 管理依赖（Python ≥ 3.12）：

```bash
# 安装主流程依赖（含导入 + 检索双链路；首次会下载 torch 等重型依赖，建议配合国内镜像源）
uv sync
```

> 说明：
> - `mcp` SDK 锁定 `>=1.10.0,<2.0`，请勿升级。
> - **RAGAS 评估模块的依赖与主流程有冲突，不能装在同一个环境里**：需另建一个独立虚拟环境，
>   并按 `eval/requirements-eval.txt` 安装评估依赖（步骤见下文「RAGAS 离线评估」一节）。

### 2. 前端（Node）

```bash
cd frontend
npm install
```

> 若构建报错，请勿手动改依赖，可 `rm -rf node_modules` 后重新 `npm install`。

---

## 🚀 使用教程

### 第一步：配置环境变量

复制 `.env.example` 为 `.env` 并填写（下为关键项示意，完整分组见 `.env.example`）：

```env
# 云端 LLM（阿里云百炼）
OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_DEFAULT_MODEL=qwen-flash
OPENAI_API_KEY=your-dashscope-key

# 向量库
MILVUS_URL=http://<milvus-host>:19530
CHUNKS_COLLECTION=kb_chunks_v2

# BGE 嵌入/重排（本地模型路径）
BGE_M3_PATH=<path>/BAAI/bge-m3
BGE_RERANKER_LARGE=<path>/BAAI/bge-reranker-large
BGE_DEVICE=cuda:1

# 评估教师模型（可选，OpenAI 兼容）
EVAL_JUDGE_PROVIDER=cloud
EVAL_JUDGE_MODEL=GLM-4.7-Flash
EVAL_JUDGE_BASE_URL=https://open.bigmodel.cn/api/paas/v4/
EVAL_JUDGE_API_KEY=your-glm-key
```

> 完整模板见仓库根目录 `.env.example`，覆盖云端 LLM / 本地 LLM serving / 百炼 MCP / BGE / Milvus / MongoDB / MinIO / MinerU / 评估教师模型 / 服务端口等全部分组；其中密钥类（`*_API_KEY`、`*_SECRET_KEY`、`*_TOKEN`）务必替换为真实值，`.env` 已被 `.gitignore` 忽略、不会入库。

### 第二步：启动后端

```bash
uv run uvicorn api.main:app --host 0.0.0.0 --port 8200
# 或
python -m api.main
```

### 第三步：启动前端

```bash
cd frontend
npm run dev
# 浏览器访问 http://localhost:5173
```

前端开发服务器将 `/api` 前缀请求代理到 `http://localhost:8200`。

---

## 📖 系统使用说明

### 1. 知识库导入

在「知识库」页面上传文档（PDF / docx / xlsx / csv），系统异步执行导入任务：
`解析 → 图片摘要 → 切分 → 目的地识别 → 向量化 → 入库`，页面实时展示任务进度与反馈。

### 2. 智能问答

在「聊天」页面输入问题，支持：
- **流式回答**：答案经 SSE 实时逐字输出
- **多会话**：左侧栏切换 / 新建会话，历史自动保存
- **带引用来源**：行内 `[n]` 编号 + 文末参考来源（本地文档 / 联网）
- **意图自适应**：问答 / 行程规划 / 反问 / 闲聊自动路由

### 3. RAGAS 离线评估

评估模块的依赖与主流程**有冲突，必须装在另一个独立环境里**（见「依赖安装」一节说明）。步骤如下：

```bash
# 新建隔离环境并安装
python -m venv .venv-eval
# Windows:
.venv-eval/Scripts/pip install -e . --no-deps
.venv-eval/Scripts/pip install -r eval/requirements-eval.txt
# Linux/macOS:
# .venv-eval/bin/pip install -e . --no-deps
# .venv-eval/bin/pip install -r eval/requirements-eval.txt
```

**测试集不随仓库分发，需自备 JSONL**（一行一条，放于 `eval/datasets/` 下；完整字段定义与校验规则见 `eval/dataset_loader.py`）：

```json
{"id": "qa-001", "question": "大理古城到洱海怎么走最方便？", "reference": "可乘 8 路公交或打车约 20 分钟……", "destination": "大理", "intent": "qa"}
```

- `question` 必填；`reference` 可空（为空则该轮 `context_recall` 标 n/a）
- `destination` / `intent` 可选，仅用于报告分组统计；非法行告警跳过，不中断整体加载

准备完成后，在隔离环境中运行（把 `your_dataset.jsonl` 换成你的文件名）：

```bash
# 离线评估（使用测试集已有的 answer/contexts）
python -m eval.main --dataset eval/datasets/your_dataset.jsonl --mode offline

# 在线评估（跑真实查询链路采集上下文后再打分）
python -m eval.main --dataset eval/datasets/your_dataset.jsonl --mode online

# 干跑校验（只校验数据集与组件可用性，不调用 LLM）
python -m eval.main --mode offline --dry-run
```

> 注意：需通过 `python -m eval.main`（模块方式）运行，避免 `eval.main` 内部相对导入失败；其余可选参数见 `python -m eval.main --help`（`--metrics` / `--judge-provider` / `--judge-model` / `--embedding-provider` / `--include-web` 等）。

评估产出四件套报告（`eval/reports/`）：控制台汇总、`report.md`、`scores.json`、`per_sample.csv`（bad case 明细）。

> 教师模型（judge）默认走**云端 OpenAI 兼容端点**，由 `.env` 的 `EVAL_JUDGE_PROVIDER` / `EVAL_JUDGE_MODEL` / `EVAL_JUDGE_BASE_URL` / `EVAL_JUDGE_API_KEY` 指定（未安装隔离评估环境或网络不通时，主流程不受影响，仅评估模块无法打分）。如需切换为本地模型，可用 `--judge-provider local --judge-model qwen3.5-9B`。若选用免费额度的云端模型（如 `GLM-4.7-Flash`）跑批，易触发账户级 429 限流导致整批失败，建议改用付费 / 更高配额的教师模型。

### 4. 自定义提示词

所有 LLM 提示词集中存放于 `conf/prompts/` 下的 YAML 文件，**修改提示词无需改动任何代码**：

- `conf/prompts/query_prompts.yaml` — 查询链路（意图识别 / 联网判断 / 行程规划 / 问答 / 闲聊）
- `conf/prompts/import_prompts.yaml` — 导入链路（目的地识别）
- `conf/prompts/loader.py` — YAML 加载器（`lru_cache`，各节点经其直接取 key）

YAML 是提示词的**唯一来源**：各节点在模块加载时通过 `load_query_prompts()` / `load_import_prompts()` 一次性取回 key→模板映射（进程内缓存），运行时按 key 取值，中间无任何适配层。

模板中的 `{xxx}` 为槽位，由各节点在运行时填充。

