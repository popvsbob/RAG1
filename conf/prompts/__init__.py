"""提示词包：提示词内容统一存放在同目录的 YAML 文件中，本模块负责加载。

约定：
- conf/prompts/query_prompts.yaml  —— 查询链路提示词（检索侧 v2）
- conf/prompts/import_prompts.yaml —— 导入链路提示词
- 修改提示词只需编辑对应 YAML 文件，无需改动任何 Python 代码
"""
from conf.prompts.loader import load_query_prompts, load_import_prompts

__all__ = ["load_query_prompts", "load_import_prompts"]
