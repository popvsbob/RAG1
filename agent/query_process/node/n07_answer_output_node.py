"""答案输出节点（查询侧 n07，检索侧 v2）

设计规格（与用户共同确认）：
- 四分支（判定顺序）：
  1. 反问透传：clarify_question 非空 → 直出，不调 LLM，不带引用
  2. chitchat：无 web_docs → 推荐引导直答（不带引用）；有 web_docs → 小结联网信息 + 文末参考来源
  3. planning → 一次性 CoT：本地切片 + 天气 + 联网三个独立区块，行内 [n] 引用 + 文末参考来源
  4. qa → 知识问答：本地切片 + 联网区块，行内 [n] 引用 + 文末参考来源
- LLM：全部用 main_model（qwen3.5-27B，本地 serving）
- 引用规则：上下文每条自带编号 [n]（本地区块从 1 编，web 接续），行内标 [n]；
  文末参考来源：本地=「文件标题 > 章节标题」，web=「标题 - URL」
- 历史回填（所有分支都写）：user + assistant 两条（destinations/intent 一并入库）
- MCP 结果不进精排，作为独立上下文区块
"""

from typing import Dict, List, Tuple

from agent.query_process.base import BaseNode
from agent.query_process.state import QueryGraphState
from conf.prompts.loader import load_query_prompts
from utils.llm_client_util import get_local_llm_client
from utils.mongo_history_util import save_chat_message
from utils.stream_bus_util import is_registered, emit_by_state

# 查询链路提示词（YAML，进程内缓存一次；改提示词请编辑 conf/prompts/query_prompts.yaml）
P = load_query_prompts()


class AnswerOutputNode(BaseNode):
    name = "answer_output_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 收集本节点实际进入 prompt 的引用条目（编号与行内 [n] 严格一致）
        self._sources: List[dict] = []

        # 1. 反问透传：不调 LLM，不带引用
        clarify = (state.get("clarify_question") or "").strip()
        if clarify:
            state["answer"] = clarify
            state["prompt"] = ""
            state["sources"] = []
            self._write_history(state)
            return state

        # 2. 按意图构建提示词并生成答案
        intent = state.get("intent") or "qa"
        if intent == "chitchat":
            prompt = self._build_chitchat_prompt(state)
        elif intent == "planning":
            prompt = self._build_planning_prompt(state)
        else:
            prompt = self._build_qa_prompt(state)

        state["prompt"] = prompt
        state["sources"] = self._sources
        state["answer"] = self._invoke_generate(state, prompt)

        # 3. 历史回填（所有分支都写）
        self._write_history(state)
        return state

    # ==================== 提示词构建 ====================

    def _build_planning_prompt(self, state: QueryGraphState) -> str:
        """planning：本地 + 天气 + 联网 三个独立区块。"""
        char_budget = self.config.max_context_chars
        question = self._display_query(state)

        local_context, char_budget, next_idx = self._format_local_context(
            state.get("reranked_docs") or [], char_budget)
        web_context, char_budget, next_idx = self._format_web_context(
            state.get("web_docs") or [], char_budget, next_idx)
        weather_context, char_budget = self._format_weather_context(
            state.get("weather_info") or {}, char_budget)
        history_str, _ = self._format_chat_history(state.get("history") or [], char_budget)

        return P["planning_cot_prompt"].format(
            local_context=local_context,
            weather_context=weather_context,
            web_context=web_context,
            history=history_str or "暂无历史对话",
            question=question,
        )

    def _build_qa_prompt(self, state: QueryGraphState) -> str:
        """qa：本地 + 联网两个区块。"""
        char_budget = self.config.max_context_chars
        question = self._display_query(state)

        local_context, char_budget, next_idx = self._format_local_context(
            state.get("reranked_docs") or [], char_budget)
        web_context, char_budget, next_idx = self._format_web_context(
            state.get("web_docs") or [], char_budget, next_idx)
        history_str, _ = self._format_chat_history(state.get("history") or [], char_budget)

        return P["qa_answer_prompt"].format(
            local_context=local_context,
            web_context=web_context,
            history=history_str or "暂无历史对话",
            question=question,
        )

    def _build_chitchat_prompt(self, state: QueryGraphState) -> str:
        """闲聊推荐引导：有 web_docs 时带联网区块（文末参考来源由提示词规则控制）。"""
        char_budget = self.config.max_context_chars
        question = self._display_query(state)

        _, _, next_idx = self._format_local_context(
            state.get("reranked_docs") or [], char_budget)  # 闲聊路径一般无本地检索，占位保持编号一致
        web_context, char_budget, next_idx = self._format_web_context(
            state.get("web_docs") or [], char_budget, next_idx)
        history_str, _ = self._format_chat_history(state.get("history") or [], char_budget)

        return P["chitchat_guide_prompt"].format(
            web_context=web_context,
            history=history_str or "暂无历史对话",
            question=question,
        )

    def _display_query(self, state: QueryGraphState) -> str:
        """展示用问题：反问/闲聊用原始问题；其余优先拼接子查询（更完整）。"""
        sub_queries = state.get("sub_queries") or []
        joined = "；".join(str(sq.get("query") or "").strip() for sq in sub_queries
                          if isinstance(sq, dict) and sq.get("query"))
        return joined or state.get("original_query") or ""

    # ==================== 上下文格式化 ====================

    def _format_local_context(self, reranked_docs: List[Dict], char_budget: int) -> Tuple[str, int, int]:
        """本地切片区块，编号从 [1] 起；返回 (文本, 剩余预算, 下一个可用编号)。"""
        formatted_lines = []
        used_chars = 0
        idx = 1

        for doc in reranked_docs:
            if not isinstance(doc, dict):
                continue
            content = (doc.get("content") or "").strip()
            if not content:
                continue
            source_label = " > ".join(
                x for x in [(doc.get("file_title") or "").strip(), (doc.get("title") or "").strip()] if x
            ) or "知识库切片"
            entry = f"[{idx}] 来源：知识库 | {source_label}\n{content}"

            if used_chars + len(entry) > char_budget:
                break
            formatted_lines.append(entry)
            self._sources.append({
                "index": idx,
                "kind": "local",
                "label": source_label,
                "url": None,
            })
            used_chars += len(entry) + 2
            idx += 1

        text = "\n\n".join(formatted_lines) if formatted_lines else "知识库暂无相关内容"
        return text, char_budget - used_chars, idx

    def _format_web_context(self, web_docs: List[Dict], char_budget: int, start_idx: int) -> Tuple[str, int, int]:
        """联网结果区块，编号接续本地区块；返回 (文本, 剩余预算, 下一个可用编号)。"""
        formatted_lines = []
        used_chars = 0
        idx = start_idx

        for doc in web_docs:
            if not isinstance(doc, dict):
                continue
            snippet = (doc.get("snippet") or doc.get("content") or "").strip()
            if not snippet:
                continue
            title = (doc.get("title") or "").strip()
            url = (doc.get("url") or "").strip()
            head = f"[{idx}] 来源：联网搜索 | {title}" + (f" | {url}" if url else "")
            entry = f"{head}\n{snippet}"

            if used_chars + len(entry) > char_budget:
                break
            formatted_lines.append(entry)
            self._sources.append({
                "index": idx,
                "kind": "web",
                "label": title,
                "url": url or None,
            })
            used_chars += len(entry) + 2
            idx += 1

        text = "\n\n".join(formatted_lines) if formatted_lines else "（联网搜索无结果）"
        return text, char_budget - used_chars, idx

    def _format_weather_context(self, weather_info: Dict, char_budget: int) -> Tuple[str, int]:
        """天气区块（planning 用）；无数据时给占位。"""
        text = (weather_info or {}).get("text") or ""
        city = (weather_info or {}).get("city") or ""
        if not text:
            return "（未获取到天气信息，规划时请注明天气数据缺失）", char_budget
        entry = f"目的地：{city}\n{text}"
        return entry, char_budget - len(entry)

    def _format_chat_history(self, chat_history: List[Dict], char_budget: int) -> Tuple[str, int]:
        """历史对话区块（顺次扣减预算）。"""
        formatted_lines = []
        used_chars = 0
        role_label_map = {"user": "用户", "assistant": "助手"}

        for message in chat_history:
            role = message.get("role", "")
            text = message.get("text", "")
            if not text or role not in role_label_map:
                continue

            formatted_line = f"{role_label_map[role]}: {text}"
            used_chars += len(formatted_line) + 1

            if used_chars > char_budget:
                return "\n".join(formatted_lines), char_budget - used_chars

            formatted_lines.append(formatted_line)

        return "\n".join(formatted_lines), char_budget - used_chars

    # ==================== LLM 生成 ====================

    def _invoke_generate(self, state: QueryGraphState, prompt: str) -> str:
        """生成答案。

        两种路径：
        - request_id 已注册（API 流式场景）→ `llm.stream(prompt)` 逐 chunk 发 `token` 事件并累积全文；
        - 未注册（命令行/冒烟测试）→ 保持原有 `llm.invoke(prompt)` 一次性生成，行为完全不变。
        """
        self.log_step("generate", "生成答案（main_model）")
        llm_client = get_local_llm_client(self.config.main_model)
        if llm_client is None:
            raise RuntimeError("本地 LLM 客户端初始化失败（检查 LOCAL_LLM_BASE_URL/LOCAL_LLM_API_KEY）")

        request_id = state.get("request_id") or ""
        if is_registered(request_id):
            # 流式路径：逐 chunk 发 token 事件，累积全文（幂等：无注册时 is_registered 返回 False）
            chunks: List[str] = []
            for chunk in llm_client.stream(prompt):
                delta = ""
                if isinstance(chunk, str):
                    delta = chunk
                else:
                    delta = (getattr(chunk, "content", None) or "")
                if delta:
                    chunks.append(delta)
                    emit_by_state(state, {"type": "token", "delta": delta})
            answer = "".join(chunks).strip()
        else:
            response = llm_client.invoke(prompt)
            answer = (getattr(response, "content", "") or "").strip()

        return answer or "抱歉，暂时无法生成回答，请稍后重试。"

    # ==================== 历史回填 ====================

    def _write_history(self, state: QueryGraphState):
        """写 user + assistant 两条历史（所有分支都写；失败不阻断）。"""
        session_id = state.get("session_id", "")
        original_query = state.get("original_query", "")

        # 改写查询 = 子查询拼接；闲聊/反问无子查询时用原始问题
        sub_queries = state.get("sub_queries") or []
        rewritten_query = "；".join(
            str(sq.get("query") or "").strip() for sq in sub_queries
            if isinstance(sq, dict) and sq.get("query")
        ) or original_query

        # destinations = 子查询城市 ∪ params.destination
        destinations = set()
        for sq in sub_queries:
            if isinstance(sq, dict):
                for d in (sq.get("destinations") or []):
                    if str(d).strip():
                        destinations.add(str(d).strip())
        dest_in_params = str((state.get("params") or {}).get("destination") or "").strip()
        if dest_in_params:
            destinations.add(dest_in_params)

        intent = state.get("intent") or ""
        try:
            save_chat_message(
                session_id=session_id,
                role="user",
                text=original_query,
                rewritten_query=rewritten_query,
                destinations=sorted(destinations),
                intent=intent,
            )
            if state.get("answer"):
                save_chat_message(
                    session_id=session_id,
                    role="assistant",
                    text=state["answer"],
                    rewritten_query=rewritten_query,
                    destinations=sorted(destinations),
                    intent=intent,
                )
        except Exception as e:
            self.logger.warning(f"写入历史记录失败: {e}")


if __name__ == "__main__":
    from agent.query_process.base import setup_logging

    setup_logging()

    print("=" * 60)
    print("开始测试: 答案输出节点 (AnswerOutputNode)")
    print("=" * 60)

    # 场景 1：qa 带引用
    mock_state = {
        "session_id": "test_answer_session",
        "original_query": "大理有什么好玩的？",
        "intent": "qa",
        "clarify_question": "",
        "sub_queries": [{"query": "大理景点推荐", "destinations": ["大理"]}],
        "params": {"destination": "大理"},
        "reranked_docs": [
            {"chunk_id": "c1", "title": "洱海环湖", "file_title": "大理旅游攻略",
             "content": "洱海环湖骑行是最经典的玩法，全程约120公里。", "source": "local"},
            {"chunk_id": "c2", "title": "崇圣寺三塔", "file_title": "大理旅游攻略",
             "content": "崇圣寺三塔是大理标志性建筑，门票75元。", "source": "local"},
        ],
        "web_docs": [
            {"title": "大理旅游官方指南", "snippet": "大理当前处于旅游旺季，建议提前预订住宿。",
             "url": "https://example.com/dali"},
        ],
        "weather_info": {},
        "history": [],
        "answer": "",
    }

    result = AnswerOutputNode().process(mock_state)
    print(f"\n=== qa 答案 ===\n{result.get('answer', '')[:500]}")
