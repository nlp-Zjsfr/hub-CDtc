"""
Web 运行面板的本地服务（只用标准库，不需要额外装依赖）。

它做两件事：
  1. 把 web/index.html 托管出去；
  2. /api/research?question=... 用 **SSE** 把 research.run 的事件流实时推给前端——
     主 agent 派发了谁、每个 subagent 调了什么工具、拿到什么观察、最后怎么综述，
     都是一边跑一边推，而不是等整条轨迹跑完再返回。

为什么用线程 + queue：主流程是 asyncio（run_agent 里用 to_thread 并发跑模型），
而 http.server 是每请求一线程。于是让一个工作线程跑 asyncio.run，emit 把事件塞进
线程安全的 queue，请求线程从 queue 里取出来写 SSE。两边天然解耦，也不用改 harness。

启动：
  python server.py                 # http://127.0.0.1:8000
  python server.py --port 9000 --open
"""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import research
from common import llm_client

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"


class Handler(BaseHTTPRequestHandler):
    server_version = "ResearchDesk/1.0"

    # ── 静态文件 ────────────────────────────────────────────────────────
    def do_GET(self) -> None:  # noqa: N802 (标准库回调名)
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._serve(WEB / "index.html", "text/html; charset=utf-8")
            return
        if path == "/api/research":
            self._stream_research()
            return
        self.send_error(404, "not found")

    def _serve(self, file: Path, ctype: str) -> None:
        try:
            data = file.read_bytes()
        except OSError:
            self.send_error(404, f"{file.name} 不存在")
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    # ── SSE 事件流 ──────────────────────────────────────────────────────
    def _stream_research(self) -> None:
        question = (parse_qs(urlparse(self.path).query).get("question", [""])[0]).strip()
        if not question:
            self.send_error(400, "缺少 question 参数")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        events: "queue.Queue[dict | None]" = queue.Queue()

        def emit(event: dict) -> None:
            events.put(event)

        def worker() -> None:
            """在独立线程里跑整条 async 管线；事件全从 emit 进来。"""
            try:
                session = asyncio.run(research.run(question, emit=emit))
                events.put({"type": "session", "session": session})
            except llm_client.LLMConfigError as e:
                events.put({"type": "error", "message": str(e)})
            except Exception as e:                       # 兜底：错误也要让前端看到
                events.put({"type": "error", "message": f"{type(e).__name__}: {e}"})
            finally:
                events.put(None)                          # 哨兵：结束

        threading.Thread(target=worker, daemon=True).start()

        try:
            while True:
                event = events.get()
                if event is None:
                    break
                self._write_sse(event)
            self._write_raw(b"event: end\ndata: {}\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass                                          # 前端关掉了页面，正常收场

    def _write_sse(self, event: dict) -> None:
        payload = json.dumps(event, ensure_ascii=False)
        self._write_raw(f"data: {payload}\n\n".encode("utf-8"))

    def _write_raw(self, chunk: bytes) -> None:
        self.wfile.write(chunk)
        self.wfile.flush()

    def log_message(self, fmt: str, *args) -> None:        # 收敛日志噪音
        if "/api/research" in (args[0] if args else ""):
            return
        super().log_message(fmt, *args)


def main() -> None:
    p = argparse.ArgumentParser(description="投研协作台的 Web 运行面板")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = p.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"投研协作台运行面板已启动：{url}")
    print("（需要先设置 LLM_API_KEY；实时面板会调用真实模型）")
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
