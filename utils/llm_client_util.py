import os, logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

cache_llm_client = {}


def get_llm_client(mode_name: str = None, temperature: float = 0.0, response_format: bool = False):
    """

    Returns: 返回LLM客户端对象
    # 自己加的提供:dashscope
    # 兼容OpenAI: LangChain LangGraph(集成OpenAI)
    缓存的对象是：client
    缓存的key: 不同的节点用不同的模型以及同一个节点用不同响应格式
    """

    # 1. 获取模型的名字
    model_name = mode_name or os.getenv('ITEM_MODEL', "qwen-flash")
    api_key = os.getenv('OPENAI_API_KEY', "")  # 密钥只从 .env 读，禁止硬编码默认值
    api_base = os.getenv('OPENAI_API_BASE', "https://dashscope.aliyuncs.com/compatible-mode/v1")

    cache_key = (mode_name, response_format)  # 复合缓存key(a,b)

    # 2. 缓存命中 直接返回
    if cache_key in cache_llm_client:
        return cache_llm_client[cache_key]

    # 3. 返回的内容格式
    model_kwargs = {}
    if response_format:
        model_kwargs['response_format'] = {"type": "json_object"}
    try:
        # 4. 定义模型实例
        client = ChatOpenAI(
            model_name=model_name,
            openai_api_key=api_key,
            openai_api_base=api_base,
            temperature=temperature,
            extra_body={"enable_thinking": False},
            model_kwargs=model_kwargs
        )

        # 5. 同步数据
        cache_llm_client[cache_key] = client

        # 6. 返回
        return client
    except Exception as e:
        logger.error(f"LLM客户端创建失败,原因:{str(e)}")
        return None


def get_local_llm_client(model_name: str, temperature: float = 0.0, response_format: bool = False):
    """
    连接本地 OpenAI 兼容 serving（vLLM/Ollama 均可），返回 LLM 客户端。

    - 端点/密钥来自 config.local_llm_base_url / config.local_llm_api_key
    - 不传 extra_body={"enable_thinking": False}（vLLM 兼容性，避免未知字段报错）
    - response_format=True 时请求 json_object 输出；serving 不支持时由调用方做正则退化
    - 缓存 key = ("local", model_name, response_format)；创建失败返回 None（调用方负责报错/回退）
    """
    from conf.config import get_config
    cfg = get_config()

    if not cfg.local_llm_base_url:
        logger.error("LOCAL_LLM_BASE_URL 未配置，无法创建本地 LLM 客户端")
        return None

    cache_key = ("local", model_name, response_format)
    if cache_key in cache_llm_client:
        return cache_llm_client[cache_key]

    model_kwargs = {}
    if response_format:
        model_kwargs['response_format'] = {"type": "json_object"}

    try:
        client = ChatOpenAI(
            model_name=model_name,
            openai_api_base=cfg.local_llm_base_url,
            openai_api_key=cfg.local_llm_api_key or "empty",
            temperature=temperature,
            model_kwargs=model_kwargs
        )
        cache_llm_client[cache_key] = client
        return client
    except Exception as e:
        logger.error(f"本地 LLM 客户端创建失败(model={model_name}),原因:{str(e)}")
        return None


if __name__ == '__main__':
    llm_client = get_llm_client(mode_name="qwen-flash", response_format=False)

    import json

    # ai_message = llm_client.invoke("你好，请问您是谁?")
    # 使用本质发送请求（底层将model_kwargs的所有参数都在发送请求之前拼接到请求体身上）
    ai_message = llm_client.invoke("您好，请给我讲一个笑话，返回json格式：{\"key\":\"value\"}")
    print(ai_message.content)

    # json对象 json字符串
    json_object = json.loads(ai_message.content)
