"""
页面服务：为「多国 AI 新闻调研（派生 Subagent + 主 Agent 汇总对比）」提供单文件网页与运行接口。

只用 Python 标准库（http.server），不引入额外 Web 框架。
默认监听 127.0.0.1:8000，仅本机访问。

接口：
  GET  /                  -> 302 跳转 /team/
  GET  /team/             -> 单文件演示页面
  GET  /api/health        -> 健康检查 + DeepSeek 配置状态（不暴露密钥）
  GET  /api/samples       -> 示例问题与 12 国名单（不触发 LangGraph import）
  POST /api/team/run      -> 跑一轮多智能体调研，默认 live=true（全部 Agent 调用 DeepSeek API）
                             body: {"live": true, "question": "...", "countries": [...], "top_k": 4}

启动方式（在 week12 目录）：
  $env:DEEPSEEK_API_KEY = "sk-xxx"
  python serve.py            # http://127.0.0.1:8000/team/
  python serve.py --port 8010
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import llm_client  # noqa: E402
from common.countries import ALL_COUNTRY_NAMES, DIMENSION_LABELS  # noqa: E402

PAGE_ROOT = (ROOT / "multi_agent" / "page").resolve()
_MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


def _safe_error(e: Exception) -> str:
    text = re.sub(r"https?://\S+", "<地址已隐去>", f"{type(e).__name__}: {e}")
    return text[:260]


class Handler(BaseHTTPRequestHandler):
    server_version = "Week12SubagentLab/1.0"

    def _send_json(self, obj, status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", _MIME.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/team/")
            self.end_headers()
            return
        if path == "/api/health":
            self._send_json({"ok": True, "llm": llm_client.describe_config()})
            return
        if path == "/api/samples":
            from multi_agent.run_team import SAMPLE_QUESTIONS
            self._send_json({
                "samples": SAMPLE_QUESTIONS,
                "countries": list(ALL_COUNTRY_NAMES),
                "dimensions": list(DIMENSION_LABELS),
                "llm": llm_client.describe_config(),
            })
            return
        if path.startswith("/team/"):
            target = (PAGE_ROOT / (path[len("/team/"):] or "index.html")).resolve()
            if (target == PAGE_ROOT or PAGE_ROOT in target.parents) and target.is_file():
                self._send_file(target)
            else:
                self._send_json({"error": "not found"}, 404)
            return
        self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
        except (ValueError, json.JSONDecodeError):
            self._send_json({"error": "请求体不是合法 JSON"}, 400)
            return
        if not isinstance(body, dict):
            self._send_json({"error": '请求体应为 JSON 对象，如 {"question": "..."}'}, 400)
            return

        if path != "/api/team/run":
            self._send_json({"error": "not found"}, 404)
            return
        if "question" in body and not str(body.get("question") or "").strip():
            self._send_json({"error": "问题不能为空"}, 400)
            return

        # 默认 live=True（所有 Agent 默认调用 DeepSeek API）
        live = bool(body.get("live", True))
        raw_countries = body.get("countries")
        countries = [str(c).strip() for c in raw_countries if str(c).strip()] if isinstance(raw_countries, list) else []
        top_k = int(body.get("top_k") or 4)

        try:
            from multi_agent.run_team import run_team
            result = run_team(
                live=live,
                question=str(body.get("question") or ""),
                countries=countries,
                top_k=top_k,
            )
        except Exception as e:
            self._send_json({"error": _safe_error(e)}, 502)
            return
        self._send_json(result)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[serve] {self.command} {self.path}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="多国 AI 新闻调研多智能体演示页面服务")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    cfg = llm_client.describe_config()
    key_state = f"已配置 ({cfg['via']})" if cfg["configured"] else "未检测到 DEEPSEEK_API_KEY / LLM_API_KEY"
    print(f"演示页面已启动：http://127.0.0.1:{args.port}/team/")
    print(f"默认模型：DeepSeek API ({cfg['model']} @ {cfg['base_url']}) · 密钥状态：{key_state}")
    print("按 Ctrl+C 结束。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
