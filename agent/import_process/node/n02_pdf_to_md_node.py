"""
文档解析节点（n02）—— 旅游知识库版

设计规格（与用户共同确认）：
- PDF → MinerU 官方云裸 HTTP 异步流程：申请上传地址 → PUT 文件 → 轮询 → 下载解压
  轮询策略：指数退避（初始 5s，每次翻倍，上限 20s），总超时 10 分钟
- docx → markitdown 库 + docx 图片插件（图片落 images/ 目录）
- xlsx/csv → pandas 按表头逐行解析为陈述句（一行一句"表头为值"，每 sheet 一个二级标题），
  不走 markitdown；docx 内嵌表格仍由 n04 线性化处理
- HTTP 重试按状态码区分：429 与 5xx 可重试（退避），其余 4xx 客户端错误不重试直接抛
- 保底：
  · 轮询超时（10 分钟）→ TimeoutError，日志含文件名，标记失败
  · 云端解析 failed → 重试外层会再提交（最多 2 轮），仍失败报错
  · zip 下载失败 → 退避重试 3 次，仍失败报错
  · 解析结果 md 为空 → 报错
"""

import contextlib
import time
import zipfile
from pathlib import Path
from typing import Tuple

import requests

from agent.import_process.base import BaseNode, setup_logging
from agent.import_process.state import ImportGraphState

# MinerU 云解析默认参数
_DEFAULT_MODEL_VERSION = "vlm"
_DEFAULT_LANGUAGE = "ch"
# markitdown 库解析覆盖的文件类型（xlsx/csv 已改走 pandas）
_MARKITDOWN_TYPES = {"docx"}
# pandas 解析覆盖的表格文件类型
_PANDAS_TYPES = {"xlsx", "csv"}


class PdfToMdNode(BaseNode):
    """文档解析节点（PDF 走 MinerU 云，docx 走 markitdown，xlsx/csv 走 pandas）

    设计原则：像素排版（PDF）必须 MinerU；原生结构化（docx）用库更准更轻；
    表格文件（xlsx/csv）用 pandas 按表头解析为陈述句，语义最友好。
    内部按 state['file_type'] 分发，统一产出 md_path，下游 n03/n04 不感知差异。
    """

    name = "pdf_to_md_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 1. 参数校验
        file_path, file_type = self._validate_inputs(state)

        # 2. 输出目录
        file_dir = Path(state.get("file_dir") or Path(file_path).parent)
        output_dir = file_dir / Path(file_path).stem
        output_dir.mkdir(parents=True, exist_ok=True)

        # 3. 按类型分发解析
        if file_type == "pdf":
            md_path = self._parse_pdf_via_mineru(file_path, output_dir)
        elif file_type in _MARKITDOWN_TYPES:
            md_path = self._parse_via_markitdown(file_path, file_type, output_dir)
        elif file_type in _PANDAS_TYPES:
            md_path = self._parse_table_via_pandas(file_path, file_type, output_dir)
        else:
            raise ValueError(f"[{self.name}] 不支持的解析类型: {file_type}")

        # 4. 写回 state
        state["md_path"] = str(md_path)
        return state

    # ==================== 参数校验 ====================

    def _validate_inputs(self, state: ImportGraphState) -> Tuple[str, str]:
        """参数校验：取文件路径与类型，校验文件存在且类型受支持。"""
        self.log_step("step1", "参数校验")
        file_path = state.get("pdf_path") or state.get("import_file_path", "")
        file_type = state.get("file_type", "")
        if not file_path:
            raise ValueError(f"[{self.name}] 文件路径缺失")
        if not file_type:
            raise ValueError(f"[{self.name}] file_type 缺失（应由入口节点写入）")

        p = Path(file_path)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"[{self.name}] 文件不存在: {file_path}")

        supported = {"pdf"} | _MARKITDOWN_TYPES | _PANDAS_TYPES
        if file_type not in supported:
            raise ValueError(f"[{self.name}] 不支持的文件类型: {file_type}")
        self.logger.info(f"待解析文件: {p.name} (type={file_type})")
        return file_path, file_type

    # ==================== HTTP 重试 helper（按状态码区分） ====================

    def _request_with_retry(self, method: str, url: str, tries: int = 3, **kwargs) -> requests.Response:
        """带状态码区分的请求重试。

        - 429 或 5xx：视为可重试（服务端/限流问题），指数退避后重试
        - 其余 4xx：客户端问题，raise_for_status() 直接抛，不重试
        - 网络异常（无状态码）：视为可重试，同上退避
        重试耗尽 → RuntimeError（含 URL 与最后一次错误）。
        应用于：申请上传地址（POST）/ PUT 上传 / zip 下载（GET）；轮询 GET 不套用（由 deadline 兜底）。
        """
        last_err = None
        for attempt in range(1, tries + 1):
            try:
                resp = requests.request(method, url, **kwargs)
                code = resp.status_code
                if code == 429 or 500 <= code < 600:
                    # 429 按 5xx 处理（退避重试）
                    last_err = f"HTTP {code}"
                    self.logger.warning(f"请求可重试错误 HTTP {code}（第{attempt}/{tries}次）: {url}")
                elif code >= 400:
                    # 其余 4xx：客户端问题，不重试
                    resp.raise_for_status()
                else:
                    return resp
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = repr(e)
                self.logger.warning(f"请求网络异常（第{attempt}/{tries}次）: {e}")
            if attempt < tries:
                time.sleep(2 ** (attempt - 1))  # 退避：1s / 2s / 4s
        raise RuntimeError(f"[{self.name}] 请求重试 {tries} 次仍失败: {url}，最后错误: {last_err}")

    # ==================== markitdown 库解析（docx） ====================

    def _parse_via_markitdown(self, file_path: str, file_type: str, output_dir: Path) -> Path:
        """用 markitdown 库把 docx 转成 markdown 并落盘。

        docx 启用 docx-image 插件提取图片到 output_dir/images/，md 内用相对路径引用。
        """
        self.log_step("step2", f"markitdown 解析: {Path(file_path).name}")
        try:
            # 惰性导入：markitdown 依赖 magika 较重，避免模块加载时拖慢图编译
            from markitdown import MarkItDown
        except ImportError as e:
            raise RuntimeError(f"[{self.name}] 未安装 markitdown: {e}")

        md_inst = MarkItDown()
        # 注册 docx 图片提取插件
        try:
            from markitdown_docx_image_plugin import register_converters
            register_converters(md_inst)
        except ImportError:
            self.logger.warning("未安装 markitdown-docx-image-plugin，docx 图片将无法提取")

        abs_path = str(Path(file_path).resolve())
        try:
            # chdir 到 output_dir：图片落到 output_dir/images/，
            # md 内引用 images/xxx（相对路径，与 md 同级，下游 n03 可直接用）
            with contextlib.chdir(output_dir):
                result = md_inst.convert(abs_path, image_output_dir="images")
        except Exception as e:
            raise RuntimeError(f"[{self.name}] markitdown 解析失败: {e}")

        md_content = result.markdown or ""
        if not md_content.strip():
            raise ValueError(f"[{self.name}] markitdown 解析结果为空: {file_path}")

        md_path = output_dir / f"{Path(file_path).stem}.md"
        md_path.write_text(md_content, encoding="utf-8")
        self.logger.info(f"markitdown 解析完成，写入: {md_path}")
        return md_path

    # ==================== pandas 解析（xlsx/csv → 陈述句） ====================

    def _parse_table_via_pandas(self, file_path: str, file_type: str, output_dir: Path) -> Path:
        """用 pandas 把 xlsx/csv 按表头逐行解析为陈述句 markdown。

        规则（与用户共同确认）：
        - 每 sheet 一个二级标题（## sheet名）
        - 一行一句：`表头为值，表头为值。`（空值单元格跳过）
        - 行间空行（一段一句）
        """
        self.log_step("step2", f"pandas 解析表格: {Path(file_path).name}")
        try:
            import pandas as pd
        except ImportError as e:
            raise RuntimeError(f"[{self.name}] 未安装 pandas: {e}")

        # 1. 读取 sheets（dtype=str 保持原始文本，keep_default_na=False 空值为空串）
        if file_type == "csv":
            sheets = None
            for enc in ("utf-8-sig", "gbk"):
                try:
                    sheets = {"sheet1": pd.read_csv(
                        file_path, dtype=str, keep_default_na=False, encoding=enc
                    )}
                    break
                except (UnicodeDecodeError, UnicodeError):
                    self.logger.warning(f"csv 以 {enc} 读取失败，尝试下一编码")
            if sheets is None:
                raise ValueError(f"[{self.name}] csv 读取失败（utf-8/gbk 均失败）: {file_path}")
        else:
            try:
                sheets = pd.read_excel(file_path, sheet_name=None, dtype=str, keep_default_na=False)
            except Exception as e:
                raise ValueError(f"[{self.name}] xlsx 读取失败: {file_path}, 错误: {e}")

        # 2. 按表头逐行生成陈述句
        parts = []
        for sheet_name, df in sheets.items():
            if df is None or df.empty:
                self.logger.warning(f"sheet 为空跳过: {sheet_name}")
                continue
            parts.append(f"## {sheet_name}")
            for _, row in df.iterrows():
                cells = [f"{col}为{row[col]}" for col in df.columns if str(row[col]).strip()]
                if cells:
                    parts.append("，".join(cells) + "。")

        md_content = "\n\n".join(parts)
        if not md_content.strip():
            raise ValueError(f"[{self.name}] 表格解析结果为空（所有 sheet 均为空）: {file_path}")

        md_path = output_dir / f"{Path(file_path).stem}.md"
        md_path.write_text(md_content, encoding="utf-8")
        self.logger.info(f"pandas 解析完成，写入: {md_path}")
        return md_path

    # ==================== MinerU 云解析（PDF） ====================

    def _parse_pdf_via_mineru(self, pdf_path: str, output_dir: Path) -> Path:
        """MinerU 官方云裸 HTTP 异步流程：申请地址 → PUT → 轮询 → 下载解压。"""
        # 申请地址 + PUT + 轮询（整体带重试）
        zip_url = self._submit_and_poll_with_retry(pdf_path)
        # 下载 zip 并解压
        self._download_and_extract_with_retry(zip_url, output_dir)
        # 定位 md
        return self._locate_md(output_dir)

    def _headers(self) -> dict:
        """构造 MinerU 鉴权请求头。"""
        token = self.config.mineru_token
        if not token:
            raise ValueError(f"[{self.name}] MINERU_TOKEN 未配置")
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    def _submit_and_poll_with_retry(self, pdf_path: str) -> str:
        """申请上传地址 → PUT 文件 → 轮询结果，整体失败重试。"""
        max_attempts = self.config.mineru_submit_retries
        last_err = None
        for attempt in range(1, max_attempts + 1):
            try:
                self.log_step("step2", f"MinerU 申请上传地址并上传文件（第{attempt}次）")
                batch_id, upload_url = self._apply_upload_address(pdf_path)
                self._put_file(upload_url, pdf_path)
                zip_url = self._poll_batch(batch_id, pdf_path)
                return zip_url
            except ValueError:
                # 配置错误（如 token 缺失）不可重试，立即抛出
                raise
            except Exception as e:
                last_err = e
                self.logger.warning(f"MinerU 提交/解析失败（第{attempt}次）: {e}")
                if attempt < max_attempts:
                    time.sleep(5)
        raise RuntimeError(f"[{self.name}] MinerU 提交/解析重试 {max_attempts} 次仍失败: {last_err}")

    def _apply_upload_address(self, pdf_path: str) -> Tuple[str, str]:
        """申请上传地址，返回 (batch_id, upload_url)。"""
        p = Path(pdf_path)
        body = {
            "files": [{"name": p.name}],
            "enable_formula": True,
            "enable_table": True,
            "language": _DEFAULT_LANGUAGE,
            "model_version": _DEFAULT_MODEL_VERSION,
        }
        url = f"{self.config.mineru_base_url}/file-urls/batch"
        resp = self._request_with_retry(
            "POST", url, headers=self._headers(), json=body, timeout=30
        )
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"申请上传地址失败: {data.get('msg')}")
        payload = data["data"]
        batch_id = payload["batch_id"]
        file_urls = payload["file_urls"]
        if not file_urls:
            raise RuntimeError("申请上传地址失败: file_urls 为空")
        self.logger.info(f"获得 batch_id={batch_id}")
        return batch_id, file_urls[0]

    def _put_file(self, upload_url: str, pdf_path: str):
        """PUT 文件二进制到上传地址（阿里云 OSS presigned URL）。"""
        with open(pdf_path, "rb") as f:
            file_bytes = f.read()
        # OSS presigned PUT：不设鉴权头，直接传二进制
        self._request_with_retry("PUT", upload_url, data=file_bytes, timeout=300)
        self.logger.info(f"文件上传完成: {Path(pdf_path).name}")

    def _poll_batch(self, batch_id: str, pdf_path: str) -> str:
        """轮询 batch 状态（指数退避），返回 zip 下载地址。超时或解析失败抛异常。

        退避策略（与用户共同确认）：初始 mineru_poll_initial_interval（5s），
        每次轮询后间隔翻倍，上限 mineru_poll_max_interval（20s）；
        总超时 mineru_poll_timeout（600s，10 分钟），超时报错且日志含文件名。
        """
        self.log_step(
            "step3",
            f"MinerU 轮询解析结果（指数退避 {self.config.mineru_poll_initial_interval}s 起，"
            f"上限 {self.config.mineru_poll_max_interval}s，总超时 {self.config.mineru_poll_timeout}s）"
        )
        url = f"{self.config.mineru_base_url}/extract-results/batch/{batch_id}"
        file_name = Path(pdf_path).name
        interval = self.config.mineru_poll_initial_interval
        max_interval = self.config.mineru_poll_max_interval
        deadline = time.time() + self.config.mineru_poll_timeout
        last_state = None

        while True:
            if time.time() > deadline:
                # 轮询超时 = 失败报错，日志含文件名，标记失败
                raise TimeoutError(
                    f"[{self.name}] MinerU 轮询超时（{self.config.mineru_poll_timeout}s），"
                    f"文件: {file_name}"
                )
            try:
                resp = requests.get(url, headers=self._headers(), timeout=30)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                self.logger.warning(f"轮询请求失败，稍后重试: {e}")
                time.sleep(interval)
                interval = min(interval * 2, max_interval)
                continue

            if data.get("code") != 0:
                self.logger.warning(f"轮询返回异常: {data.get('msg')}")
                time.sleep(interval)
                interval = min(interval * 2, max_interval)
                continue

            results = data.get("data", {}).get("extract_result", [])
            if not results:
                self.logger.warning("extract_result 为空，稍后重试")
                time.sleep(interval)
                interval = min(interval * 2, max_interval)
                continue

            r = results[0]
            state_ = r.get("state")
            if state_ != last_state:
                self.logger.info(f"任务状态: {state_}（间隔 {interval}s）")
                last_state = state_

            if state_ == "done":
                zip_url = r.get("full_zip_url")
                if not zip_url:
                    raise RuntimeError("解析完成但 full_zip_url 为空")
                self.logger.info("MinerU 解析完成，获得 zip 下载地址")
                return zip_url
            if state_ == "failed":
                err_msg = r.get("err_msg", "")
                raise RuntimeError(f"MinerU 解析失败: {err_msg}（文件: {file_name}）")
            # pending / running → 继续等
            time.sleep(interval)
            interval = min(interval * 2, max_interval)

    def _download_and_extract_with_retry(self, zip_url: str, output_dir: Path):
        """下载 zip 并解压（带重试）。"""
        self.log_step("step4", "MinerU 下载并解压结果 zip")
        max_attempts = self.config.mineru_download_retries
        last_err = None
        for attempt in range(1, max_attempts + 1):
            try:
                zip_path = output_dir / "result.zip"
                self._download_zip(zip_url, zip_path)
                self._extract_zip(zip_path, output_dir)
                try:
                    zip_path.unlink()
                except OSError:
                    pass
                self.logger.info(f"结果已解压到 {output_dir}（第{attempt}次）")
                return
            except Exception as e:
                last_err = e
                self.logger.warning(f"下载/解压失败（第{attempt}次）: {e}")
                if attempt < max_attempts:
                    time.sleep(3)
        raise RuntimeError(f"[{self.name}] 下载/解压重试 {max_attempts} 次仍失败: {last_err}")

    def _download_zip(self, zip_url: str, zip_path: Path):
        """流式下载 zip 到本地（429/5xx 退避重试由 _request_with_retry 统一处理）。"""
        resp = self._request_with_retry("GET", zip_url, stream=True, timeout=300)
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        self.logger.info(f"zip 已下载: {zip_path.name}")

    @staticmethod
    def _extract_zip(zip_path: Path, output_dir: Path):
        """解压 zip 到指定目录。"""
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(output_dir)

    def _locate_md(self, output_dir: Path) -> Path:
        """递归查找第一个 .md 作为解析结果。"""
        self.log_step("step5", "定位解析后的 md")
        mds = list(output_dir.rglob("*.md"))
        if not mds:
            raise FileNotFoundError(f"[{self.name}] 未在 {output_dir} 找到 .md 文件")
        md_path = mds[0]
        self.logger.info(f"定位到 md: {md_path}")
        return md_path


############ 测试 ###############
if __name__ == "__main__":
    setup_logging()
    node = PdfToMdNode()

    test_state = {
        "import_file_path": r"./temp-files/大理洱海环湖攻略.pdf",
        "file_dir": r"./temp-files",
        "file_type": "pdf",
    }
    result = node.process(test_state)
    print(f"md_path = {result.get('md_path')}")
