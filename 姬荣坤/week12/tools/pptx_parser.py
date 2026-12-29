#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Parse an arbitrary local .pptx into structured text.

This is the worker tool used by both the main agent and its subagents for the
week12 multi-agent test. It is intentionally deterministic and offline: it
reads slide text, tables, speaker notes and page structure with python-pptx.
It does not call PowerPoint or a model, so it is safe to use inside subagents.

The existing week11 RAG index stays untouched. This tool is for reading *other*
.pptx decks that the user points at.
"""

from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag.ingest import extract_deck  # noqa: E402

TOOL_NAME = "parse_pptx"

PARSE_PPTX_TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "解析任意本地 .pptx 文件，返回标题、页数、章节目录和每页的正文/"
            "表格/讲者备注。该工具不修改源文件、不调用模型。"
            "适合主agent自己解析或交给子agent解析指定课件；"
            "mode=outline 只看目录，mode=full 看全部页面文字。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pptx_path": {
                    "type": "string",
                    "description": "本地 .pptx 文件绝对路径。",
                },
                "mode": {
                    "type": "string",
                    "enum": ["full", "outline"],
                    "description": "full=全部页面文字（默认）；outline=只要标题与章节。",
                },
            },
            "required": ["pptx_path"],
        },
    },
}


class PptxParseProvider:
    """Function-Calling tool provider for parse_pptx."""

    name = TOOL_NAME

    def __init__(self):
        self._cache: dict[str, tuple[int, int, dict[str, Any]]] = {}
        self._lock = threading.RLock()

    def openai_tools(self) -> list[dict]:
        return [PARSE_PPTX_TOOL]

    def normalize_args(self, tool_name: str, args: dict) -> dict:
        if not isinstance(args, dict):
            args = {}
        path = str(args.get("pptx_path", "") or args.get("path", "") or "").strip()
        mode = str(args.get("mode", "") or "full").strip().lower()
        if mode not in {"full", "outline"}:
            mode = "full"
        return {"pptx_path": path, "mode": mode}

    def _read_deck(self, path: Path) -> dict[str, Any]:
        resolved = path.expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"找不到 PPTX：{resolved}")
        if resolved.suffix.lower() != ".pptx":
            raise ValueError(
                f"只支持 .pptx：{resolved.name}。老格式 .ppt 请先在 PowerPoint 里另存为 .pptx。"
            )
        stat = resolved.stat()
        key = str(resolved)
        with self._lock:
            cached = self._cache.get(key)
            if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
                return cached[2]
        slides = extract_deck(resolved)
        if not slides:
            raise ValueError(f"PPTX 中没有幻灯片：{resolved}")
        title = slides[0].get("title") or resolved.stem
        outline = [
            {
                "slide": slide["slide"],
                "section": slide.get("section", ""),
                "title": slide.get("title", ""),
            }
            for slide in slides
        ]
        deck = {
            "title": title,
            "slide_count": len(slides),
            "outline": outline,
            "slides": slides,
        }
        with self._lock:
            self._cache[key] = (stat.st_mtime_ns, stat.st_size, deck)
        return deck

    @staticmethod
    def _format_full(deck: dict[str, Any]) -> str:
        lines = [
            f"课件标题：{deck['title']}",
            f"总页数：{deck['slide_count']}",
            "",
        ]
        for slide in deck["slides"]:
            number = slide["slide"]
            section = slide.get("section", "")
            title = slide.get("title", "")
            lines.append(f"===== 第 {number} 页 · {section} · {title} =====")
            body = str(slide.get("pre_body") or "").strip()
            if body:
                lines.append(body)
            if slide.get("has_picture") or slide.get("has_chart"):
                lines.append(
                    "【视觉提示】本页含图片/图表；当前解析只返回文字、表格和备注，"
                    "不包含图片内部的视觉信息。"
                )
            lines.append("")
        return "\n".join(lines).strip()

    def call(self, tool_name: str, args: dict) -> dict:
        started = time.time()
        if tool_name != self.name:
            return {
                "ok": False,
                "tool": tool_name,
                "error": f"未知工具 {tool_name!r}；可用工具是 {self.name}",
                "elapsed_ms": 0.0,
            }
        args = self.normalize_args(tool_name, args)
        path_text = args["pptx_path"]
        if not path_text:
            return {
                "ok": False,
                "tool": self.name,
                "error": "缺少 pptx_path。",
                "effective_args": args,
                "elapsed_ms": 0.0,
            }
        try:
            resolved = Path(path_text).expanduser().resolve()
            deck = self._read_deck(resolved)
        except Exception as exc:
            return {
                "ok": False,
                "tool": self.name,
                "error": f"{type(exc).__name__}: {exc}",
                "effective_args": args,
                "elapsed_ms": round((time.time() - started) * 1000, 2),
            }

        payload: dict[str, Any] = {
            "ok": True,
            "tool": self.name,
            "pptx_path": str(resolved),
            "title": deck["title"],
            "slide_count": deck["slide_count"],
            "outline": deck["outline"],
            "mode": "parse",
            "parse_mode": args["mode"],
            "effective_args": args,
            "elapsed_ms": round((time.time() - started) * 1000, 2),
        }
        if args["mode"] == "full":
            content = self._format_full(deck)
            payload["content"] = content
            payload["content_chars"] = len(content)
            payload["notice"] = (
                "已返回文字、表格、讲者备注和页级结构；图片/图表内部信息未展开。"
            )
        return payload


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="parse_pptx 自检")
    parser.add_argument("pptx")
    parser.add_argument("--mode", choices=["full", "outline"], default="outline")
    args = parser.parse_args()
    provider = PptxParseProvider()
    result = provider.call(TOOL_NAME, {"pptx_path": args.pptx, "mode": args.mode})
    print(json.dumps(result, ensure_ascii=False, indent=2))
