"""
目的地识别节点（n05）—— 旅游知识库版

设计规格（与用户共同确认）：
- 只识别【城市级目的地】单一字段（content_type 内容类型识别已整体删除）
- 文件名正则匹配预设字典（城市 substring 匹配 file_title，长名优先），命中免 LLM
- 未命中 → LLM 识别：上下文 = 全部 chunk 的 title/parent_title 去重拼接 + 前 destination_chunk_k(3) 块 content
- 识别结果回填 state 与每个 chunk（字段名 destination）
- 目的地拼接：非 UNKNOWN 时直接拼进每个 chunk 的 content 首行（{destination}\\n{breadcrumb+正文}），
  UNKNOWN 不拼；拼接发生在切分之后，不占 1000 token 切分预算
- 保底：识别为空/失败 → 存 "UNKNOWN"，日志标记文件名（file_name + file_title）供后续单独处理
- kb_destinations_v2 目的地嵌入入库链路已整体删除（检索侧只做标量过滤，不做目的地关键字向量匹配）
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from agent.import_process.base import BaseNode, setup_logging
from agent.import_process.state import ImportGraphState
from conf.config import get_config
from conf.prompts.loader import load_import_prompts
from utils.llm_client_util import get_llm_client

# ==================== 目的地字典 ====================
# 中国热门旅游城市（城市级），按名称长度降序避免短名误命中
_DESTINATION_DICT = sorted({
    "北京", "上海", "天津", "重庆",
    "石家庄", "承德", "秦皇岛", "唐山", "太原", "大同", "平遥", "呼和浩特", "包头", "鄂尔多斯",
    "哈尔滨", "长春", "吉林", "延吉", "沈阳", "大连", "丹东", "鞍山",
    "南京", "苏州", "无锡", "扬州", "常州", "南通", "杭州", "宁波", "温州", "绍兴", "舟山",
    "合肥", "黄山", "芜湖", "福州", "厦门", "泉州", "漳州", "武夷山", "南昌", "九江", "庐山", "景德镇",
    "郑州", "洛阳", "开封", "武汉", "宜昌", "长沙", "张家界", "凤凰", "岳阳",
    "广州", "深圳", "珠海", "汕头", "湛江", "南宁", "桂林", "阳朔", "北海", "海口", "三亚", "三沙",
    "成都", "都江堰", "乐山", "峨眉山", "贵阳", "遵义", "安顺", "昆明", "大理", "丽江",
    "香格里拉", "西双版纳", "腾冲", "拉萨", "日喀则", "林芝",
    "西安", "咸阳", "延安", "兰州", "敦煌", "嘉峪关", "天水", "西宁", "格尔木", "银川", "中卫",
    "乌鲁木齐", "喀什", "伊宁", "阿勒泰", "吐鲁番",
    "香港", "澳门", "台北", "高雄", "垦丁", "花莲",
}, key=len, reverse=True)

# 识别失败兜底标记（检索侧按 destination in [识别目的地, "UNKNOWN"] 过滤）
UNKNOWN = "UNKNOWN"

# 导入链路提示词（YAML，进程内缓存一次；改提示词请编辑 conf/prompts/import_prompts.yaml）
P = load_import_prompts()


class DestinationRecognitionNode(BaseNode):
    """目的地识别节点"""

    name = "destination_recognition"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 1. 参数校验
        file_title, chunks, config = self._validate_inputs(state)

        # 2. 识别目的地（字典优先，未命中 LLM）
        destination = self._recognize(state, file_title, chunks, config)
        if destination == UNKNOWN:
            self.logger.warning(
                f"目的地识别为 UNKNOWN，待后续单独处理: file_name={state.get('file_name', '')}, "
                f"file_title={file_title}"
            )
        else:
            self.logger.info(f"识别结果：destination={destination!r}")

        # 3. 回填到 state 与所有 chunk
        self._fill_labels(destination, state, chunks)

        # 4. 非 UNKNOWN 目的地 → 拼进每个 chunk 的 content 首行（UNKNOWN 不拼）
        if destination != UNKNOWN:
            for chunk in chunks:
                chunk["content"] = f"{destination}\n{chunk['content']}"
            self.logger.info(f"目的地 [{destination}] 已拼入 {len(chunks)} 个 chunk 的 content 首行")

        return state

    # ==================== 参数校验 ====================

    def _validate_inputs(self, state: ImportGraphState) -> Tuple[str, List[Dict[str, Any]], Any]:
        self.log_step("step1", "校验输入参数")
        config = get_config()
        file_title = state.get("file_title")
        chunks = state.get("chunks")
        if not file_title:
            raise ValueError(f"[{self.name}] file_title 缺失")
        if not chunks or not isinstance(chunks, list):
            raise ValueError(f"[{self.name}] chunks 为空或无效")
        if config.destination_chunk_k <= 0:
            raise ValueError(f"[{self.name}] destination_chunk_k 无效")
        self.logger.info(f"待识别文件：{file_title}，切片数：{len(chunks)}")
        return file_title, chunks, config

    # ==================== 识别（字典优先 + LLM 兜底） ====================

    def _recognize(self, state: ImportGraphState, file_title: str,
                   chunks: List[Dict[str, Any]], config) -> str:
        """识别目的地。字典命中直接用；未命中走 LLM；失败/为空一律 UNKNOWN。"""
        self.log_step("step2", "识别目的地（字典优先，LLM 兜底）")

        dest_hit = self._match_destination(file_title)
        if dest_hit:
            self.logger.info(f"字典命中：destination={dest_hit}（免 LLM）")
            return dest_hit

        context = self._prepare_context(chunks, config)
        result = self._recognize_by_llm(file_title, context)
        destination = (result.get("destination") or "").strip() if isinstance(result, dict) else ""
        if isinstance(destination, str) and destination.upper() == UNKNOWN:
            destination = ""
        if not destination:
            return UNKNOWN
        return destination

    def _match_destination(self, file_title: str) -> Optional[str]:
        if not file_title:
            return None
        for city in _DESTINATION_DICT:
            if city in file_title:
                return city
        return None

    def _prepare_context(self, chunks: List[Dict[str, Any]], config) -> str:
        """构建 LLM 上下文 = 全部标题章节（title/parent_title 去重拼接）+ 前 N 块 content 原样。

        n04 已保证每块 content ≤1000 token（代码块除外），总上下文规模可控，无需再截断。
        """
        self.log_step("step3", f"构建 LLM 上下文（标题章节 + 前 {config.destination_chunk_k} 块）")

        # 1. 标题章节：title / parent_title 按出现顺序去重
        titles: List[str] = []
        seen = set()
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            for key in ("title", "parent_title"):
                t = (chunk.get(key) or "").strip()
                if t and t not in seen:
                    seen.add(t)
                    titles.append(t)

        # 2. 前 N 块 content 原样
        parts = []
        if titles:
            parts.append("【标题章节】\n" + "\n".join(f"- {t}" for t in titles))
        front_chunks = [c for c in chunks[:config.destination_chunk_k] if isinstance(c, dict)]
        if front_chunks:
            snippets = [f"【切片-{i + 1}】{c.get('content', '')}" for i, c in enumerate(front_chunks)]
            parts.append("【内容切片】\n" + "\n\n".join(snippets))

        return "\n\n".join(parts)

    def _recognize_by_llm(self, file_title: str, context: str) -> Dict[str, Any]:
        """LLM 输出 {"destination": "..."}。JSON 解析失败重试 1 次，仍失败返回空 dict 由上层回退。"""
        self.log_step("step4", "LLM 识别目的地（JSON 输出）")
        llm_client = get_llm_client(response_format=True)
        if llm_client is None:
            self.logger.warning("LLM 客户端初始化失败，回退默认值")
            return {}

        prompt = P["destination_user_prompt_template"].format(file_title=file_title, context=context)
        messages = [
            SystemMessage(content=P["destination_system_prompt"]),
            HumanMessage(content=prompt),
        ]

        max_attempts = 2  # 首次 + 重试 1 次
        for attempt in range(1, max_attempts + 1):
            try:
                response = llm_client.invoke(messages)
                content = getattr(response, "content", "").strip()
                # 容错：剥离可能的 markdown 代码块标记
                if content.startswith("```"):
                    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.MULTILINE).strip()
                result = json.loads(content)
                self.logger.info(f"LLM 输出：{result}")
                if isinstance(result, dict):
                    return result
                raise ValueError(f"LLM 输出不是 dict: {type(result)}")
            except Exception as e:
                self.logger.warning(f"LLM 调用/JSON 解析失败（第 {attempt}/{max_attempts} 次）：{e}")
        return {}

    # ==================== 回填 ====================

    def _fill_labels(self, destination: str,
                     state: ImportGraphState, chunks: List[Dict[str, Any]]):
        """回填目的地到 state 和每个 chunk。"""
        self.log_step("step5", "回填目的地到 state 与 chunks")
        for chunk in chunks:
            if isinstance(chunk, dict):
                chunk["destination"] = destination
        state["destination"] = destination


############ 测试 ###############
if __name__ == "__main__":
    import json
    setup_logging()
    node = DestinationRecognitionNode()

    print("=== 字典匹配单测 ===")
    cases = [
        ("北京三日游攻略", "北京"),
        ("丽江古城自由行", "丽江"),
        ("西安兵马俑门票", "西安"),
        ("成都美食餐厅推荐", "成都"),
        ("未知目的地的攻略", None),
    ]
    for ft, exp_d in cases:
        d = node._match_destination(ft)
        ok = (d == exp_d)
        print(f"  {ft} -> dest={d}(期望{exp_d}) {'✓' if ok else '✗'}")

    print("\n=== 完整流程（字典命中，不调 LLM；验证 content 拼接）===")
    state = {
        "file_name": "大理洱海环湖攻略.pdf",
        "file_title": "大理洱海环湖攻略",
        "chunks": [
            {"title": "环湖路线", "parent_title": "大理洱海环湖攻略", "content": "大理洱海环湖攻略 > 环湖路线\n才村码头出发，沿环海西路向北。"},
        ],
    }
    res = node.process(state)
    print(f"  destination = {res.get('destination')}")
    print(f"  chunk.content = {res['chunks'][0]['content']!r}")

    print("\n=== 完整流程（字典未命中走 UNKNOWN 分支，LLM 失效时回退）===")
    state2 = {
        "file_name": "小众目的地攻略.md",
        "file_title": "小众目的地攻略",
        "chunks": [{"title": "概览", "parent_title": "小众目的地攻略", "content": "某地介绍。"}],
    }
    res2 = node.process(state2)
    print(f"  destination = {res2.get('destination')}（LLM 不可用时应为 UNKNOWN）")
    print(f"  chunk.content 未拼接 = {res2['chunks'][0]['content']!r}")
