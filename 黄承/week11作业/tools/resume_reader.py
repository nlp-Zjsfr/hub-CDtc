"""
PDF 简历读取。

只做一件事：把一份 PDF 按页取成纯文字，供面试官工具按页调阅。
不做 OCR——扫描件没有文字层时如实返回「读不到」，让面试官去要一份可复制文本，
而不是把一片空白当成「候选人没写经历」。
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

# 单次 read 返回的字符上限：简历一般很短，这个上限只为防止异常文件把窗口灌满。
MAX_CHARS = 8000


class ResumeReader:
    """打开一次、按页留存；之后 read() 都是内存切片。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"找不到简历文件：{self.path}")
        with pymupdf.open(self.path) as doc:
            # get_text 只取文字层；图片型扫描件在这里拿到空串。
            self.pages: list[str] = [p.get_text("text") for p in doc]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def has_text(self) -> bool:
        return any(p.strip() for p in self.pages)

    def read(self, page_from: int = 1, page_to: int = 0) -> str:
        """按页返回文字，每页以「[第N页]」开头，便于面试时引用页码。

        page_from / page_to 都是 1 起、含两端；page_to <= 0 表示读到最后一页。
        页码越界会被夹到有效范围，不报错——模型偶尔会传一个乐观的页数。
        """
        if not self.has_text:
            return (f"（{self.path.name} 没有可提取的文字层：可能是扫描件或图片版）"
                    "请提供可复制文本的简历版本，或先做 OCR。")

        start = max(1, min(int(page_from or 1), self.page_count))
        end = int(page_to or 0)
        end = self.page_count if end <= 0 else max(start, min(end, self.page_count))

        chunks: list[str] = []
        total = 0
        for n in range(start, end + 1):
            seg = f"[第{n}页]\n{self.pages[n - 1].strip()}"
            if total + len(seg) > MAX_CHARS:
                chunks.append(f"（已到单次读取上限，未展开第{n}页及以后；请分段再读）")
                break
            chunks.append(seg)
            total += len(seg)
        return "\n\n".join(chunks)
