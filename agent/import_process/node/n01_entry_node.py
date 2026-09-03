import os
from pathlib import Path

from agent.import_process.base import BaseNode, setup_logging
from agent.import_process.state import ImportGraphState

# 支持的上传文件类型
# .pdf  → MinerU 云解析；.md → 直接入库图；.docx → markitdown 库解析；.xlsx/.csv → pandas 解析
_SUPPORTED_SUFFIXES = {".pdf", ".md", ".docx", ".xlsx", ".csv"}
# 需走文档解析节点（n02）库解析的类型
_DOC_PARSE_SUFFIXES = {".docx", ".xlsx", ".csv"}


class EntryNode(BaseNode):
    """入口节点（导入流程第一位）

    职责：
    1. 路径校验：文件存在、是普通文件、可读
    2. 格式校验：仅支持 .pdf / .md / .docx / .xlsx / .csv
    3. 大小校验：非空、不超过配置的上限
    4. 产出文件元数据：file_dir / file_name / file_type / file_size / file_title
    5. 根据文件类型设置路由标志

    注：文件幂等检查（content_hash 查重）已整体删除，重复导入会重复入库（已接受）。
    """

    name = "entry"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 1. 获取文件路径
        self.log_step("Step1", "[获取文件路径]")
        file_dir = state.get("file_dir")
        import_file_path = state.get("import_file_path")
        if not file_dir or not import_file_path:
            raise ValueError(f"[{self.name}] file_dir 或 import_file_path 缺失")

        path = Path(import_file_path)

        # 2. 路径校验
        self.log_step("Step2", "[校验文件路径]")
        if not path.exists():
            raise FileNotFoundError(f"[{self.name}] 文件不存在: {import_file_path}")
        if not path.is_file():
            raise ValueError(f"[{self.name}] 路径不是普通文件: {import_file_path}")
        if not os.access(path, os.R_OK):
            raise PermissionError(f"[{self.name}] 文件不可读: {import_file_path}")

        # 3. 格式校验
        self.log_step("Step3", "[校验文件格式]")
        suffix = path.suffix.lower()
        if suffix not in _SUPPORTED_SUFFIXES:
            raise ValueError(
                f"[{self.name}] 不支持的文件类型 {suffix}，仅支持 {_SUPPORTED_SUFFIXES}"
            )

        # 4. 大小校验（保底：空文件直接报错）
        self.log_step("Step4", "[校验文件大小]")
        file_size = path.stat().st_size
        if file_size == 0:
            raise ValueError(f"[{self.name}] 文件为空: {import_file_path}")
        max_bytes = self.config.max_upload_size_mb * 1024 * 1024
        if file_size > max_bytes:
            raise ValueError(
                f"[{self.name}] 文件过大: {file_size} 字节，"
                f"上限 {self.config.max_upload_size_mb}MB"
            )

        # 5. 写入文件元数据
        self.log_step("Step5", "[写入文件元数据]")
        self._fill_metadata(state, path, file_dir, suffix, file_size)

        # 6. 设置路由标志，交给后续节点
        self.log_step("Step6", "[设置路由标志]")
        if suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path
        elif suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        elif suffix in _DOC_PARSE_SUFFIXES:
            state["is_doc_parse_enabled"] = True
            # import_file_path 即为待解析路径，n02 内部按 file_type 分发（docx→markitdown / xlsx,csv→pandas）
        else:
            # 理论不可达（Step3 已拦截），保险起见
            raise ValueError(f"[{self.name}] 不支持的文件类型 {suffix}")

        return state

    # ==================== 内部方法 ====================

    def _fill_metadata(
        self,
        state: ImportGraphState,
        path: Path,
        file_dir: str,
        suffix: str,
        file_size: int,
    ) -> None:
        """把文件元数据统一写入 state。"""
        state["file_dir"] = file_dir
        state["file_name"] = path.name
        state["file_type"] = suffix.lstrip(".")
        state["file_title"] = path.stem
        state["file_size"] = file_size


############ 测试 ###############
if __name__ == "__main__":
    setup_logging()

    # 测试时请改为本地真实文件路径
    test_state = {
        "file_dir": r"./temp-files",
        "import_file_path": r"./temp-files/test.md",
    }

    entry_node = EntryNode()
    processed_state = entry_node(test_state)

    import json
    print(json.dumps(processed_state, ensure_ascii=False, indent=4, default=str))
