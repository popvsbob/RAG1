"""全局配置管理模块

集中管理导入/查询两条流程的所有配置项，支持环境变量覆盖。
通过 get_config() 获取懒加载的全局单例。
"""

from dataclasses import dataclass, field
from typing import Optional, Set
import os

from dotenv import load_dotenv
load_dotenv()


@dataclass
class AppConfig:
    """全局配置（导入流程 + 查询流程共用）。"""

    # ==================== 上传/入口校验（导入） ====================
    max_upload_size_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))  # 单文件上传大小上限（MB）
    )

    # ==================== 文档切分（导入） ====================
    # 计量单位：token（BGE-M3 tokenizer，与嵌入模型一致，见 utils/token_util.py）
    # 只有总预算：chunk = 标题注入（breadcrumb）+ 正文，合计 ≤ chunk_size_tokens；不拆分正文/注入预算
    chunk_size_tokens: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE_TOKENS", "1000"))  # 块总预算（token，标题注入+正文合计）
    )
    merge_short_tokens: int = field(
        default_factory=lambda: int(os.getenv("MERGE_SHORT_TOKENS", "300"))  # 触发短块合并的阈值
    )
    overlap_tokens: int = field(
        default_factory=lambda: int(os.getenv("OVERLAP_TOKENS", "100"))  # 切分重叠（token）
    )
    title_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("TITLE_MAX_TOKENS", "50"))  # 标题/parent_title/breadcrumb 截断（token）
    )
    img_context_tokens: int = field(
        default_factory=lambda: int(os.getenv("IMG_CONTEXT_TOKENS", "100"))  # 图片上下文（引用前后各 100 token）
    )
    destination_chunk_k: int = field(
        default_factory=lambda: int(os.getenv("DESTINATION_CHUNK_K", "3"))  # 目的地识别 LLM 取前 N 块
    )
    image_extensions: Set[str] = field(
        default_factory=lambda: set(os.getenv("IMAGE_EXTENSIONS", ".png,.jpg,.jpeg,.gif,.bmp,.webp").split(","))
    )

    # ==================== 文本处理（查询） ====================
    max_context_chars: int = field(
        default_factory=lambda: int(os.getenv("MAX_CONTEXT_CHARS", "12000"))
    )

    # ==================== Rerank 配置 ====================
    rerank_max_top_k: int = field(
        default_factory=lambda: int(os.getenv("RERANK_MAX_TOP_K", "10"))
    )
    rerank_min_top_k: int = field(
        default_factory=lambda: int(os.getenv("RERANK_MIN_TOP_K", "3"))
    )
    rerank_gap_ratio: float = field(
        default_factory=lambda: float(os.getenv("RERANK_GAP_RATIO", "0.25"))
    )
    rerank_gap_abs: float = field(
        default_factory=lambda: float(os.getenv("RERANK_GAP_ABS", "0.5"))
    )

    # ==================== RRF 配置 ====================
    rrf_k: int = field(
        default_factory=lambda: int(os.getenv("RRF_K", "60"))
    )
    rrf_max_results: int = field(
        default_factory=lambda: int(os.getenv("RRF_MAX_RESULTS", "30"))  # RRF 融合候选池上限（喂饱 Rerank，断崖在后续兜底）
    )

    # ==================== 检索侧 v2 配置 ====================
    history_rounds: int = field(
        default_factory=lambda: int(os.getenv("HISTORY_ROUNDS", "10"))  # 历史轮数（n01 加载 + n07 上下文）
    )
    max_sub_queries: int = field(
        default_factory=lambda: int(os.getenv("MAX_SUB_QUERIES", "3"))  # 子查询上限
    )
    retrieve_top_k: int = field(
        default_factory=lambda: int(os.getenv("RETRIEVE_TOP_K", "30"))  # 每路独立 search 的 limit（Rerank 候选池）
    )
    rerank_top_n: int = field(
        default_factory=lambda: int(os.getenv("RERANK_TOP_N", "5"))  # 精排最终输出条数
    )
    default_weather_days: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_WEATHER_DAYS", "3"))  # planning 未给天数时的天气默认天数
    )

    # 本地双模型（OpenAI 兼容 serving，vLLM/Ollama 均可）
    intent_model: str = field(
        default_factory=lambda: os.getenv("INTENT_MODEL", "qwen3.5-2B")  # n01 第一次调用（意图识别）
    )
    main_model: str = field(
        default_factory=lambda: os.getenv("MAIN_MODEL", "qwen3.5-27B")  # n01 第二次调用（联网判断）+ n07 答案生成
    )
    local_llm_base_url: str = field(
        default_factory=lambda: os.getenv("LOCAL_LLM_BASE_URL", "")  # 本地 serving 地址，如 http://127.0.0.1:8000/v1
    )
    local_llm_api_key: str = field(
        default_factory=lambda: os.getenv("LOCAL_LLM_API_KEY", "")  # vLLM 无鉴权时可任意非空
    )

    # 槽位 schema（n01 提示词据此动态拼参数说明；days 与 date 拆两槽）
    planning_slots_required: list = field(
        default_factory=lambda: ["destination"]  # planning 必填槽位（缺失触发反问）
    )
    planning_slots_optional: list = field(
        default_factory=lambda: ["origin", "days", "date", "budget", "interests"]  # planning 可选槽位
    )
    qa_slots_required: list = field(
        default_factory=lambda: ["destination"]  # qa 必填槽位
    )
    qa_slots_optional: list = field(
        default_factory=lambda: []  # qa 可选槽位
    )

    # 百炼 MCP（联网搜索 + Amap 天气；Streamable HTTP + Bearer 鉴权）
    dashscope_api_key: str = field(
        default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", "")  # 百炼通用 API Key（sk-xxx）
    )
    mcp_websearch_endpoint: str = field(
        default_factory=lambda: os.getenv("MCP_WEBSEARCH_ENDPOINT",
                                          "https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp")  # WebSearch MCP endpoint
    )
    mcp_amap_endpoint: str = field(
        default_factory=lambda: os.getenv("MCP_AMAP_ENDPOINT", "")  # Amap Maps MCP endpoint（开通后填入）
    )
    mcp_weather_tool: str = field(
        default_factory=lambda: os.getenv("MCP_WEATHER_TOOL", "maps_weather")  # 天气工具名
    )
    mcp_timeout_s: int = field(
        default_factory=lambda: int(os.getenv("MCP_TIMEOUT_S", "15"))  # 单次 MCP 调用超时（秒）
    )
    mcp_retry_times: int = field(
        default_factory=lambda: int(os.getenv("MCP_RETRY_TIMES", "2"))  # MCP 失败重试次数（指数退避）
    )
    web_results_per_query: int = field(
        default_factory=lambda: int(os.getenv("WEB_RESULTS_PER_QUERY", "4"))  # 每子查询取的 web 条数
    )

    # ==================== LLM 配置 ====================
    openai_api_base: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_BASE", "")
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    default_model: str = field(
        default_factory=lambda: os.getenv("LLM_DEFAULT_MODEL", "qwen-flash")
    )
    item_model: str = field(
        default_factory=lambda: os.getenv("ITEM_MODEL", "qwen-flash")
    )
    vl_model: str = field(
        default_factory=lambda: os.getenv("VL_MODEL", "qwen3-vl-flash")
    )

    # ==================== Milvus 配置 ====================
    milvus_url: str = field(
        default_factory=lambda: os.getenv("MILVUS_URL", "")
    )
    chunks_collection: str = field(
        default_factory=lambda: os.getenv("CHUNKS_COLLECTION", "kb_chunks_v2")
    )
    collection_rebuild: bool = field(
        default_factory=lambda: os.getenv("COLLECTION_REBUILD", "0").lower() in ("1", "true", "yes")  # 是否重建集合（schema 变更时一次性触发，默认增量）
    )

    # ==================== Embedding 配置 ====================
    embedding_dim: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "1024"))
    )
    embedding_batch_size: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))  # 批量嵌入批次大小
    )
    embedding_retry_times: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_RETRY_TIMES", "2"))  # 整批嵌入失败重试次数，仍失败则降级单条
    )

    # ==================== MinIO 配置 ====================
    minio_endpoint: str = field(
        default_factory=lambda: os.getenv("MINIO_ENDPOINT", "")
    )
    minio_access_key: str = field(
        default_factory=lambda: os.getenv("MINIO_ACCESS_KEY", "")
    )
    minio_secret_key: str = field(
        default_factory=lambda: os.getenv("MINIO_SECRET_KEY", "")
    )
    minio_bucket: str = field(
        default_factory=lambda: os.getenv("MINIO_BUCKET_NAME", "knowledge-base")
    )
    minio_secure: bool = field(
        default_factory=lambda: os.getenv("MINIO_SECURE", "0").lower() in ("1", "true", "yes")
    )

    # ==================== 其他 ====================
    requests_per_minute: int = field(
        default_factory=lambda: int(os.getenv("REQUESTS_PER_MINUTE", "15"))  # 图片总结 API 速率限制
    )

    # ==================== MinerU 云解析配置（裸 HTTP） ====================
    mineru_token: str = field(
        default_factory=lambda: os.getenv("MINERU_TOKEN", "")  # MinerU 官方云 API Token
    )
    mineru_base_url: str = field(
        default_factory=lambda: os.getenv("MINERU_BASE_URL", "https://mineru.net/api/v4")  # API 基址
    )
    mineru_poll_initial_interval: int = field(
        default_factory=lambda: int(os.getenv("MINERU_POLL_INITIAL_INTERVAL", "5"))  # 指数退避轮询初始间隔（秒）
    )
    mineru_poll_max_interval: int = field(
        default_factory=lambda: int(os.getenv("MINERU_POLL_MAX_INTERVAL", "20"))  # 退避上限（秒）
    )
    mineru_poll_timeout: int = field(
        default_factory=lambda: int(os.getenv("MINERU_POLL_TIMEOUT", "600"))  # 轮询总超时（秒，默认 10 分钟）
    )
    mineru_submit_retries: int = field(
        default_factory=lambda: int(os.getenv("MINERU_SUBMIT_RETRIES", "2"))  # 申请地址/PUT 失败重试次数
    )
    mineru_download_retries: int = field(
        default_factory=lambda: int(os.getenv("MINERU_DOWNLOAD_RETRIES", "3"))  # zip 下载失败重试次数
    )

    # ==================== API 服务配置 ====================
    api_host: str = field(
        default_factory=lambda: os.getenv("API_HOST", "0.0.0.0")  # API 监听地址
    )
    api_port: int = field(
        default_factory=lambda: int(os.getenv("API_PORT", "8200"))  # API 监听端口（vite proxy 约定 /api → :8200）
    )
    upload_dir: str = field(
        default_factory=lambda: os.getenv("UPLOAD_DIR", "temp-files/uploads")  # 导入文件落盘目录（相对项目根）
    )
    chat_query_max_chars: int = field(
        default_factory=lambda: int(os.getenv("CHAT_QUERY_MAX_CHARS", "2000"))  # 对话 query 长度上限
    )
    import_task_max_workers: int = field(
        default_factory=lambda: int(os.getenv("IMPORT_TASK_MAX_WORKERS", "2"))  # 导入线程池并发数
    )
    import_task_max_queued: int = field(
        default_factory=lambda: int(os.getenv("IMPORT_TASK_MAX_QUEUED", "20"))  # 导入任务队列上限
    )
    import_task_keep_hours: int = field(
        default_factory=lambda: int(os.getenv("IMPORT_TASK_KEEP_HOURS", "24"))  # 导入任务在内存保留时长
    )
    sse_heartbeat_interval_s: int = field(
        default_factory=lambda: int(os.getenv("SSE_HEARTBEAT_INTERVAL_S", "15"))  # SSE 心跳间隔（秒）
    )

    # ==================== 评估配置（RAGAS，eval/ 模块独立使用） ====================
    # 以下配置仅被 eval/ 读取，主流程不依赖，未配置时主流程行为完全不变
    eval_judge_provider: str = field(
        default_factory=lambda: os.getenv("EVAL_JUDGE_PROVIDER", "cloud")  # judge 裁判来源：cloud / local
    )
    eval_judge_model: str = field(
        default_factory=lambda: os.getenv("EVAL_JUDGE_MODEL", "qwen-plus")  # 裁判模型
    )
    eval_judge_base_url: str = field(
        default_factory=lambda: os.getenv("EVAL_JUDGE_BASE_URL", "")  # 空则回落 openai_api_base / local_llm_base_url
    )
    eval_judge_api_key: str = field(
        default_factory=lambda: os.getenv("EVAL_JUDGE_API_KEY", "")  # 空则回落 openai_api_key / local_llm_api_key
    )
    eval_judge_mode: str = field(
        default_factory=lambda: os.getenv("EVAL_JUDGE_MODE", "md_json")  # instructor 结构化输出模式：json / md_json
    )
    eval_embedding_provider: str = field(
        default_factory=lambda: os.getenv("EVAL_EMBEDDING_PROVIDER", "bge_m3")  # bge_m3 / cloud
    )
    eval_embedding_model: str = field(
        default_factory=lambda: os.getenv("EVAL_EMBEDDING_MODEL", "text-embedding-v3")  # cloud 模式用
    )
    eval_concurrency: int = field(
        default_factory=lambda: int(os.getenv("EVAL_CONCURRENCY", "4"))  # 指标并发上限
    )
    eval_timeout_s: int = field(
        default_factory=lambda: int(os.getenv("EVAL_TIMEOUT_S", "60"))  # 单指标超时（秒）
    )
    eval_retry_times: int = field(
        default_factory=lambda: int(os.getenv("EVAL_RETRY_TIMES", "2"))  # 指标失败重试次数（指数退避）
    )
    eval_include_web: bool = field(
        default_factory=lambda: os.getenv("EVAL_INCLUDE_WEB", "0").lower() in ("1", "true", "yes")  # 联网内容是否计入 retrieved_contexts
    )
    eval_persist_history: bool = field(
        default_factory=lambda: os.getenv("EVAL_PERSIST_HISTORY", "0").lower() in ("1", "true", "yes")  # 评估跑图时是否写 Mongo 历史
    )
    eval_metrics: str = field(
        default_factory=lambda: os.getenv("EVAL_METRICS", "faithfulness,answer_relevancy,context_precision,context_recall")  # 逗号分隔的指标名
    )
    eval_dataset_path: str = field(
        default_factory=lambda: os.getenv("EVAL_DATASET_PATH", "eval/datasets/sample_qa.jsonl")  # 默认测试集
    )
    eval_report_dir: str = field(
        default_factory=lambda: os.getenv("EVAL_REPORT_DIR", "eval/reports")  # 产物目录
    )
    eval_cache_dir: str = field(
        default_factory=lambda: os.getenv("EVAL_CACHE_DIR", ".cache/ragas")  # ragas DiskCache 目录（重复跑省时）
    )

    def get_minio_base_url(self) -> str:
        """拼接 MinIO 的基础访问 URL（用于回填 Markdown 中的图片远程地址）。"""
        base_protocol = "https://" if self.minio_secure else "http://"
        return base_protocol + f"{self.minio_endpoint}"

    @classmethod
    def from_env(cls) -> "AppConfig":
        """从环境变量加载配置。"""
        return cls()


# ==================== 全局单例 ====================
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """获取配置单例（懒加载：首次调用时读环境变量并缓存）。"""
    global _config
    if _config is None:
        _config = AppConfig.from_env()
    return _config
