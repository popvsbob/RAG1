"""意图识别节点（查询侧 n01，检索侧 v2）

设计规格（与用户共同确认）：
- 节点内两次 LLM 调用：
  ① intent_model（qwen3.5-2B）：一次 JSON 出 rewritten_query / intent / params_delta /
     sub_queries / clarify_question（解析失败重试 1 次，仍失败回退 qa + 原始查询）
  ② main_model（qwen3.5-27B）：仅 intent=="chitchat" 触发，判断该闲聊是否需要联网（need_web）
- 参数合并每轮落库（merge_and_save_session_params），与是否反问解耦；意图切换时旧意图槽位清空
- 反问判定：planning/qa 合并后必填槽位（destination）仍缺失 → 保留 LLM 反问文本；chitchat 不反问
- 反问文本由 n07 透传直出，全程不再调模型
- 旧"时效性"字段废弃（联网判断取代）

替换旧 n01_item_name_confirm_node.py（该文件随 v2 删除）。
"""

import json
import logging
import re
from typing import List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from agent.query_process.base import BaseNode
from agent.query_process.state import QueryGraphState
from conf.prompts.loader import load_query_prompts
from utils.llm_client_util import get_local_llm_client
from utils.mongo_history_util import (
    get_recent_messages,
    load_session_params,
    merge_and_save_session_params,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

VALID_INTENTS = ("planning", "qa", "chitchat")

# 查询链路提示词（YAML，进程内缓存一次；改提示词请编辑 conf/prompts/query_prompts.yaml）
P = load_query_prompts()


class IntentRecognitionNode(BaseNode):
    """意图识别节点：改写/意图/参数Δ/子查询/反问 + 闲聊联网判断（节点内两次调用）"""

    name = "intent_recognition_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 1. 获取原始问题与会话 id
        original_query = (state.get("original_query") or "").strip()
        session_id = state.get("session_id") or ""
        if not original_query:
            raise ValueError(f"[{self.name}] state 字段 original_query 缺失")

        # 2. 加载历史对话与会话参数快照
        chat_history = self._load_history(session_id)
        history_text = self._build_history_text(chat_history)
        old = self._load_old_params(session_id)

        # 3. 第一次 LLM 调用（intent_model=2B）：一次 JSON 出全部结构化结果
        result = self._invoke_intent_llm(original_query, history_text, old.get("params") or {})

        intent = result["intent"]
        params_delta = result["params_delta"]
        if intent == "chitchat":
            params_delta = {}  # 闲聊不持参

        # 4. 参数合并（每轮都落库，与是否反问解耦；意图切换时旧意图槽位在函数内清空）
        params = self._merge_params(session_id, intent, params_delta)

        # 5. 子查询规整：≤max_sub_queries；destinations 缺失回填 params["destination"]；chitchat 置 []
        sub_queries = self._normalize_sub_queries(
            result["sub_queries"], intent, params, result["rewritten_query"], original_query
        )

        # 6. 反问判定：planning/qa 必填槽位在合并后 params 中仍缺失 → 保留反问文本；chitchat 不反问
        clarify_question = result["clarify_question"]
        if intent == "chitchat" or self._required_slots_filled(intent, params):
            clarify_question = ""

        # 7. 第二次 LLM 调用（仅 chitchat 触发，main_model=27B）：判断是否需要联网
        need_web = False
        if intent == "chitchat":
            need_web = self._judge_web_need(original_query, chat_history)

        # 8. 写 state
        state["intent"] = intent
        state["need_web"] = need_web
        state["params"] = params
        state["sub_queries"] = sub_queries
        state["clarify_question"] = clarify_question
        state["history"] = chat_history

        self.logger.info(
            f"意图识别完成：intent={intent}, need_web={need_web}, "
            f"params={params}, sub_queries={len(sub_queries)} 条, "
            f"clarify={'有' if clarify_question else '无'}"
        )
        return state

    # ==================== 历史与会话参数 ====================

    def _load_history(self, session_id: str) -> list:
        """取最近 history_rounds 条历史对话；取失败降级为空。"""
        if not session_id:
            return []
        try:
            return get_recent_messages(session_id, limit=self.config.history_rounds)
        except Exception as e:
            self.logger.warning(f"取历史对话失败，降级为空：{e}")
            return []

    @staticmethod
    def _build_history_text(chat_history) -> str:
        if not chat_history:
            return "暂无上下文"
        lines = []
        for msg in chat_history:
            role = msg.get("role", "")
            content = msg.get("text", "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def _load_old_params(self, session_id: str) -> dict:
        """读会话级意图+参数快照；失败降级为空结构。"""
        if not session_id:
            return {"intent": None, "params": {}}
        try:
            return load_session_params(session_id)
        except Exception as e:
            self.logger.warning(f"读会话参数失败，降级为空：{e}")
            return {"intent": None, "params": {}}

    def _merge_params(self, session_id: str, intent: str, params_delta: dict) -> dict:
        """合并落库；失败时降级为旧参数 + 本轮 delta 的内存合并（不落库）。"""
        try:
            return merge_and_save_session_params(session_id, intent, params_delta)
        except Exception as e:
            self.logger.warning(f"会话参数合并落库失败，降级内存合并：{e}")
            return dict(params_delta or {})

    # ==================== 槽位 schema 与反问判定 ====================

    def _build_slots_schema(self, old_params: dict) -> str:
        """按 config 槽位 schema 动态拼参数说明（含会话已有参数提示）。"""
        cfg = self.config
        lines = [
            f"- planning 可提取槽位：destination（必填）、{'、'.join(cfg.planning_slots_optional)}（可选）",
            f"- qa 可提取槽位：destination（必填）",
        ]
        if old_params:
            lines.append(
                "- 会话已有参数（用户未提及变更的键不要重复输出）："
                + json.dumps(old_params, ensure_ascii=False)
            )
        return "\n".join(lines)

    def _required_slots_filled(self, intent: str, params: dict) -> bool:
        """planning/qa 的必填槽位是否已在合并后参数中补齐。"""
        if intent == "planning":
            required = self.config.planning_slots_required
        elif intent == "qa":
            required = self.config.qa_slots_required
        else:
            return True
        return all(str(params.get(k) or "").strip() for k in required)

    # ==================== 第一次调用：意图识别（2B） ====================

    def _invoke_intent_llm(self, query: str, history_text: str, old_params: dict) -> dict:
        """第一次调用：JSON 输出 5 字段。解析失败重试 1 次；仍失败回退 qa+原始查询。"""
        fallback = {
            "rewritten_query": query,
            "intent": "qa",
            "params_delta": {},
            "sub_queries": [],
            "clarify_question": "",
        }
        llm = get_local_llm_client(self.config.intent_model, response_format=True)
        if llm is None:
            self.logger.warning("本地 LLM 客户端初始化失败，回退 qa + 原始查询")
            return fallback

        prompt = P["intent_recognition_user_template"].format(
            history_text=history_text,
            query=query,
            slots_schema=self._build_slots_schema(old_params),
        )
        messages = [SystemMessage(content=P["intent_recognition_system_prompt"]), HumanMessage(content=prompt)]

        # 解析失败重试 1 次（共 2 次调用）
        for attempt in range(2):
            try:
                response = llm.invoke(messages)
                parsed = self._parse_json(getattr(response, "content", ""))
                if parsed is not None:
                    return self._sanitize_result(parsed, query)
                self.logger.warning(f"意图识别 JSON 解析失败（第 {attempt + 1} 次）")
            except Exception as e:
                self.logger.warning(f"意图识别 LLM 调用失败（第 {attempt + 1} 次）：{e}")

        self.logger.warning("意图识别两次调用均失败，回退 qa + 原始查询")
        return fallback

    def _parse_json(self, content: str):
        """剥离 markdown 代码块标记后解析 JSON；失败返回 None。"""
        text = (content or "").strip()
        if not text:
            return None
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
        try:
            data = json.loads(text)
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def _sanitize_result(self, parsed: dict, query: str) -> dict:
        """规整 LLM 输出的 5 字段。"""
        intent = str(parsed.get("intent") or "").strip().lower()
        if intent not in VALID_INTENTS:
            intent = "qa"

        rewritten = str(parsed.get("rewritten_query") or "").strip() or query

        params_delta = parsed.get("params_delta")
        if not isinstance(params_delta, dict):
            params_delta = {}
        else:
            params_delta = {
                str(k).strip(): str(v) for k, v in params_delta.items() if str(k).strip()
            }

        sub_queries = parsed.get("sub_queries")
        if not isinstance(sub_queries, list):
            sub_queries = []

        clarify_question = str(parsed.get("clarify_question") or "").strip()

        return {
            "rewritten_query": rewritten,
            "intent": intent,
            "params_delta": params_delta,
            "sub_queries": sub_queries,
            "clarify_question": clarify_question,
        }

    # ==================== 子查询规整 ====================

    def _normalize_sub_queries(self, raw: list, intent: str, params: dict,
                               rewritten_query: str, original_query: str) -> List[dict]:
        """≤max_sub_queries 截断；destinations 缺失回填 params["destination"]；chitchat 置 []。"""
        if intent == "chitchat":
            return []

        fallback_dest = str(params.get("destination") or "").strip()
        fallback = [{"query": rewritten_query or original_query,
                     "destinations": [fallback_dest] if fallback_dest else []}]

        if not isinstance(raw, list) or not raw:
            return fallback

        out = []
        for item in raw[: self.config.max_sub_queries]:
            if not isinstance(item, dict):
                continue
            q = str(item.get("query") or "").strip()
            if not q:
                continue
            dests = item.get("destinations")
            dests = [str(d).strip() for d in dests] if isinstance(dests, list) else []
            dests = [d for d in dests if d]
            if not dests and fallback_dest:
                dests = [fallback_dest]
            out.append({"query": q, "destinations": dests})

        return out or fallback

    # ==================== 第二次调用：闲聊联网判断（27B） ====================

    def _judge_web_need(self, query: str, chat_history: list) -> bool:
        """闲聊联网判断：需要最新信息 → True。调用失败降级 False（不联网直答）。"""
        llm = get_local_llm_client(self.config.main_model, response_format=True)
        if llm is None:
            self.logger.warning("联网判断 LLM 客户端初始化失败，降级为不联网")
            return False

        # 取最近 3 条历史做简短上下文
        tail = chat_history[-3:] if chat_history else []
        history_tail = "\n".join(
            f"{m.get('role', '')}: {m.get('text', '')}" for m in tail
        ) or "暂无"

        prompt = P["web_need_judge_prompt"].format(history_tail=history_tail, query=query)
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            parsed = self._parse_json(getattr(response, "content", ""))
            need_web = bool(parsed and parsed.get("need_web"))
            self.logger.info(f"闲聊联网判断：need_web={need_web}")
            return need_web
        except Exception as e:
            self.logger.warning(f"联网判断调用失败，降级为不联网：{e}")
            return False


############ 测试 ###############
if __name__ == "__main__":
    from agent.query_process.base import setup_logging

    setup_logging()

    print("=" * 60)
    print("开始测试: 意图识别节点 (IntentRecognitionNode)")
    print("=" * 60)

    node = IntentRecognitionNode()
    test_state = {
        "original_query": "帮我规划一下大理3天的行程",
        "session_id": "test_intent_session",
    }
    result = node.process(test_state)
    print(f"\n=== 意图识别结果 ===")
    print(f"  intent = {result.get('intent')}")
    print(f"  need_web = {result.get('need_web')}")
    print(f"  params = {result.get('params')}")
    print(f"  sub_queries = {result.get('sub_queries')}")
    print(f"  clarify_question = {result.get('clarify_question')!r}")
