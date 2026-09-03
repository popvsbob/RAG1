"""提示词加载器：从 YAML 文件读取提示词模板。

- 提示词内容与代码解耦：改提示词只需编辑 conf/prompts/*.yaml，无需动 Python
- 首次加载后缓存（进程内），避免每个节点重复读盘
- 模板中的 {xxx} 为 str.format 槽位，由各节点在调用时填充
"""
import os
from functools import lru_cache
from typing import Dict

import yaml

_PROMPTS_DIR = os.path.dirname(os.path.abspath(__file__))


@lru_cache(maxsize=None)
def _load_yaml(filename: str) -> Dict[str, str]:
    """读取并缓存一个提示词 YAML 文件（key → 模板字符串）。"""
    path = os.path.join(_PROMPTS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"提示词文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"提示词文件格式错误（应为 key: 模板 的映射）: {path}")
    return data


@lru_cache(maxsize=None)
def load_query_prompts() -> Dict[str, str]:
    """查询链路提示词（conf/prompts/query_prompts.yaml）。

    key 列表：
    - intent_recognition_system_prompt / intent_recognition_user_template（n01 意图识别）
    - web_need_judge_prompt（n01 闲聊联网判断）
    - planning_cot_prompt / qa_answer_prompt / chitchat_guide_prompt（n07 答案生成）
    """
    return _load_yaml("query_prompts.yaml")


@lru_cache(maxsize=None)
def load_import_prompts() -> Dict[str, str]:
    """导入链路提示词（conf/prompts/import_prompts.yaml）。

    key 列表：
    - destination_system_prompt / destination_user_prompt_template（n05 目的地识别）
    """
    return _load_yaml("import_prompts.yaml")
