"""

导入流程状态类型定义



定义完整的状态结构和辅助函数

"""

from typing import TypedDict, List

import copy


class ImportGraphState(TypedDict, total=False):


    """

    导入流程图状态



    包含整个导入流程中传递的所有数据

    """

    # ==================== 控制标志 ====================

    is_md_read_enabled: bool  # 是否启用 MD 读取（.md 直接入库图，无需解析）

    is_pdf_read_enabled: bool  # 是否启用 PDF 读取（走 MinerU 解析）

    is_doc_parse_enabled: bool  # 是否启用文档解析（.docx/.xlsx/.csv 走解析节点，n02 内部分发）

    # ==================== 路径信息 ====================

    import_file_path: str  # 导入文件路径

    file_dir: str  # 导入(出)文件目录

    pdf_path: str  # PDF 文件路径

    md_path: str  # 转换后Markdown 文件路径

    # ==================== 文件信息 ====================

    file_name: str  # 文件名（含扩展名）

    file_type: str  # 文件类型（扩展名，不含点，如 pdf / md）

    file_size: int  # 文件大小（字节）

    file_title: str  # 文件标题（不含扩展名）

    destination: str  # 识别出的目的地（城市级，单一值；识别失败为 UNKNOWN）

    # ==================== 处理中间数据 ====================

    md_content: str  # Markdown 文档内容

    chunks: List  # 文档切片列表

    # ==================== 默认状态 ====================




GRAPH_DEFAULT_STATE: ImportGraphState = {

    "is_pdf_read_enabled": False,

    "is_md_read_enabled": False,

    "is_doc_parse_enabled": False,

    "file_dir": "",

    "import_file_path": "",

    "pdf_path": "",

    "md_path": "",

    "file_name": "",

    "file_type": "",

    "file_size": 0,

    "file_title": "",

    "md_content": "",

    "chunks": [],

    "destination": "",

}


def create_default_state(**overrides) -> ImportGraphState:
    """
    创建默认状态，支持覆盖

    Args:
        **overrides: 要覆盖的字段

    Returns:
        新的状态实例

    Examples:
        >>> state = create_default_state(import_file_path="doc.pdf")
    """
    state = copy.deepcopy(GRAPH_DEFAULT_STATE)
    state.update(overrides)
    return state


def get_default_state() -> ImportGraphState:
    """
    获取默认状态副本

    Returns:
        状态副本（避免全局污染）
    """
    return copy.deepcopy(GRAPH_DEFAULT_STATE)
