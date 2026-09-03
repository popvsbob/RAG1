"""MCP 节点（查询侧 n04，检索侧 v2）

设计规格（与用户共同确认）：
- Tavily 整体替换为百炼 MCP：
  * 联网搜索：WebSearch MCP（endpoint https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp，
    Streamable HTTP + Bearer 百炼 sk-xxx），qa 一律联网；planning 联网搜索附加门票/政策/人流关键词
  * 天气：Amap Maps MCP（maps_weather 工具），仅 planning 且有目的地时调用
- 工具名以 list_tools() 动态发现为准（含 "search" 的第一个工具），失败用内置兜底名
- 每子查询一次 WebSearch 调用，每查询取 web_results_per_query 条 → [{title, snippet, url}]
- 重试 mcp_retry_times 次（指数退避）；最终失败 → 空结果 + 日志，不阻断主流程
- MCP 结果不进 RRF/Rerank，独立上下文直达 n07
- Python SDK：mcp（streamablehttp_client + ClientSession）；同步节点内 asyncio.run 包装

替代旧版 Tavily 实现（tavily-python 依赖随 v2 移除）。
"""

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional, Union

from agent.query_process.base import BaseNode
from agent.query_process.state import QueryGraphState

# mcp SDK 可选依赖：未安装时节点可加载（py_compile/冒烟），调用时报错降级
# 注意：必须 mcp 1.x（pyproject 锁 <2.0）——2.x 将 streamablehttp_client 改名
# streamable_http_client 且不再支持 headers 参数
try:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    MCP_SDK_AVAILABLE = True
except ImportError as _e:  # pragma: no cover
    MCP_SDK_AVAILABLE = False
    ClientSession = None
    streamablehttp_client = None

logging.basicConfig(level=logging.INFO)

# WebSearch 工具名兜底（优先 list_tools() 动态发现）
DEFAULT_WEBSEARCH_TOOL = "web_search"
# planning 联网搜索附加的时效关键词（门票/政策/人流必须联网）
PLANNING_SEARCH_EXTRA = "门票价格 开放时间与政策 节假日人流"


class McpNode(BaseNode):
    """MCP 节点：百炼 WebSearch 联网搜索 + Amap 天气"""

    name = "mcp_node"

    def process(self, state: QueryGraphState) -> Union[QueryGraphState, Dict[str, Any]]:
        intent = state.get("intent") or ""
        params = state.get("params") or {}

        weather_info: Dict[str, Any] = {}
        web_docs: List[Dict[str, Any]] = []

        if intent == "planning":
            # 天气：仅 planning 且有目的地时调用（失败降级为空，不阻断）
            dest = str(params.get("destination") or "").strip()
            days = params.get("days") or self.config.default_weather_days
            if dest:
                weather_info = self._get_weather(dest, days)
            else:
                self.logger.warning("planning 缺少 destination，跳过天气查询")

            # 联网：门票/开放政策/节假日人流必须联网（附加时效关键词）
            web_docs = self._web_search(state.get("sub_queries") or [], extra=PLANNING_SEARCH_EXTRA)

        elif intent == "qa":
            # qa 一律联网
            web_docs = self._web_search(state.get("sub_queries") or [])

        else:
            # chitchat 且 need_web=True 被路由到此处：用原始问题联网
            web_docs = self._web_search([{
                "query": state.get("original_query") or "",
                "destinations": [],
            }])

        state["weather_info"] = weather_info
        state["web_docs"] = web_docs
        self.logger.info(f"MCP 完成：web_docs={len(web_docs)} 条, weather={'有' if weather_info else '无'}")
        return state

    # ==================== 联网搜索 ====================

    def _web_search(self, sub_queries: List[Dict[str, Any]], extra: str = "") -> List[Dict[str, Any]]:
        """每个子查询一次 WebSearch 调用；失败降级空列表，不阻断。"""
        if not self.config.dashscope_api_key:
            self.logger.warning("未配置 DASHSCOPE_API_KEY，跳过联网搜索")
            return []
        if not MCP_SDK_AVAILABLE:
            self.logger.error("mcp SDK 未安装（pip install mcp），跳过联网搜索")
            return []

        docs: List[Dict[str, Any]] = []
        for idx, sq in enumerate(sub_queries):
            query = str((sq or {}).get("query") or "").strip()
            if not query:
                continue
            search_text = f"{query} {extra}".strip() if extra else query
            result_text = self._call_mcp_tool_with_retry(
                self.config.mcp_websearch_endpoint,
                tool_name=None,  # None → list_tools 动态发现
                arguments={"query": search_text},
                fallback_tool=DEFAULT_WEBSEARCH_TOOL,
            )
            if result_text:
                docs.extend(self._extract_web_docs(result_text)[: self.config.web_results_per_query])
            else:
                self.logger.warning(f"子查询{idx} 联网搜索失败/为空，降级跳过")
        return docs

    def _extract_web_docs(self, text: str) -> List[Dict[str, Any]]:
        """宽松解析 MCP 返回文本 → [{title, snippet, url}]。"""
        text = (text or "").strip()
        if not text:
            return []
        try:
            data = json.loads(text)
        except Exception:
            # 非结构化返回：整段作为一条 snippet
            return [{"title": "", "snippet": text, "url": ""}]

        # 顶层即结果数组
        if isinstance(data, list):
            items = data
        else:
            # 常见包装层：results / data / webPages.value
            items = data.get("results")
            if items is None:
                items = data.get("data")
            if items is None:
                pages = data.get("webPages")
                items = pages.get("value") if isinstance(pages, dict) else None
            if not isinstance(items, list):
                items = [data] if isinstance(data, dict) else []

        docs = []
        for item in items:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or item.get("name") or "").strip()
            url = str(item.get("url") or item.get("link") or "").strip()
            snippet = str(item.get("content") or item.get("snippet")
                          or item.get("description") or item.get("summary") or "").strip()
            if snippet or url:
                docs.append({"title": title, "snippet": snippet, "url": url})
        return docs

    # ==================== 天气 ====================

    def _get_weather(self, city: str, days) -> Dict[str, Any]:
        """Amap maps_weather 查询；endpoint 未配置/失败 → 空字典。"""
        endpoint = self.config.mcp_amap_endpoint
        if not endpoint:
            self.logger.warning("未配置 MCP_AMAP_ENDPOINT，跳过天气查询")
            return {}
        if not self.config.dashscope_api_key:
            self.logger.warning("未配置 DASHSCOPE_API_KEY，跳过天气查询")
            return {}
        if not MCP_SDK_AVAILABLE:
            self.logger.error("mcp SDK 未安装（pip install mcp），跳过天气查询")
            return {}

        arguments: Dict[str, Any] = {"city": city}
        try:
            arguments["days"] = int(str(days))
        except (TypeError, ValueError):
            pass  # days 非法时不传，服务端用默认

        result_text = self._call_mcp_tool_with_retry(
            endpoint, tool_name=self.config.mcp_weather_tool, arguments=arguments,
        )
        if not result_text:
            return {"city": city, "days": days, "text": ""}
        return {"city": city, "days": days, "text": result_text}

    # ==================== MCP 通用调用 ====================

    def _call_mcp_tool_with_retry(self, endpoint: str, tool_name: Optional[str],
                                  arguments: Dict[str, Any],
                                  fallback_tool: str = "") -> str:
        """带重试的 MCP 工具调用（指数退避），返回工具输出文本；失败返回空串。"""
        last_err: Optional[Exception] = None
        for attempt in range(self.config.mcp_retry_times + 1):
            try:
                return self._call_mcp_tool(endpoint, tool_name, arguments, fallback_tool)
            except Exception as e:
                last_err = e
                if attempt < self.config.mcp_retry_times:
                    backoff = min(2 ** attempt, 5)
                    self.logger.warning(f"MCP 调用失败（第 {attempt + 1} 次）：{e}，{backoff}s 后重试")
                    time.sleep(backoff)
        self.logger.error(f"MCP 调用最终失败（已重试 {self.config.mcp_retry_times} 次）：{last_err}")
        return ""

    def _call_mcp_tool(self, endpoint: str, tool_name: Optional[str],
                       arguments: Dict[str, Any], fallback_tool: str = "") -> str:
        """单次 MCP 调用：Streamable HTTP + Bearer 鉴权；整体超时 mcp_timeout_s。"""

        async def _run() -> str:
            headers = {"Authorization": f"Bearer {self.config.dashscope_api_key}"}
            async with streamablehttp_client(endpoint, headers=headers) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    resolved_name = tool_name
                    if not resolved_name:
                        # 工具名动态发现：优先含 "search" 的工具；失败用兜底名
                        try:
                            tools_resp = await session.list_tools()
                            names = [t.name for t in (tools_resp.tools or [])]
                            resolved_name = next(
                                (n for n in names if "search" in n.lower()), fallback_tool or (names[0] if names else "")
                            )
                        except Exception:
                            resolved_name = fallback_tool
                    result = await session.call_tool(resolved_name, arguments)
                    return self._result_to_text(result)

        try:
            return asyncio.run(asyncio.wait_for(_run(), timeout=self.config.mcp_timeout_s))
        except Exception as e:
            raise RuntimeError(f"MCP 调用异常：{e}") from e

    @staticmethod
    def _result_to_text(result: Any) -> str:
        """CallToolResult → 文本（拼接所有 TextContent）。"""
        parts = []
        for block in (getattr(result, "content", None) or []):
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "\n".join(parts).strip()


if __name__ == '__main__':
    from agent.query_process.base import setup_logging

    setup_logging()

    print("=" * 60)
    print("开始测试: MCP 节点 (McpNode)")
    print("=" * 60)

    # 场景 1：qa 联网
    mock_state_1 = {
        "intent": "qa",
        "original_query": "故宫门票多少钱",
        "params": {"destination": "北京"},
        "sub_queries": [{"query": "北京故宫门票价格", "destinations": ["北京"]}],
    }
    result = McpNode().process(mock_state_1)
    for d in result.get("web_docs", []):
        print(json.dumps(d, ensure_ascii=False)[:200])

    # 场景 2：planning（天气 + 联网）
    mock_state_2 = {
        "intent": "planning",
        "original_query": "规划大理3天行程",
        "params": {"destination": "大理", "days": "3"},
        "sub_queries": [{"query": "大理3天行程安排", "destinations": ["大理"]}],
    }
    result2 = McpNode().process(mock_state_2)
    print(f"weather_info keys: {list(result2.get('weather_info', {}).keys())}")
    print(f"web_docs: {len(result2.get('web_docs', []))} 条")
