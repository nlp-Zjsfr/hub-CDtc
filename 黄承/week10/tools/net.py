"""
HTTP 公共层：超时、重试、失败归一化。

（这个文件没有叫 http.py：一旦库里有个顶层 `http` 模块，就会把标准库的
 `http.client` 顶掉，urllib3 在 import 阶段直接抛「partially initialized module」。
 这类命名冲突排查起来很费劲，所以从一开始就避开。）

为什么要把 requests 再包一层：
  本项目的工具打的是「公开网页」，不稳定是常态（限频、连接被重置、偶发超时）。
  统一到这一层后，「失败怎么归类」只有一处定义，工具函数里就不用各写一遍 try/except。

失败分类（与 common.trajectory.ERROR_TYPES 对齐）：
  timeout     连接/读取超时，或重试耗尽后仍是超时
  exec_error  HTTP 非 2xx、连接被重置、解码前的任何异常
  empty       不在这里判——「空结果算不算失败」取决于业务，交给各工具决定
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import requests

DEFAULT_TIMEOUT = 8.0
DEFAULT_RETRIES = 2

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

_SESSION = requests.Session()
_SESSION.headers.update({"Connection": "keep-alive", "User-Agent": DEFAULT_UA})


def _rebuild_session() -> None:
    """
    丢掉连接池并重建。

    对方主动断连时，连接池里留下的是一条已死的 socket，直接重试会拿到
    同样的 RemoteDisconnected。换一个干净的 Session 才可能成功。
    """
    global _SESSION
    try:
        _SESSION.close()
    except Exception:  # noqa: BLE001 - 关闭失败无所谓，重建即可
        pass
    _SESSION = requests.Session()
    _SESSION.headers.update({"Connection": "keep-alive", "User-Agent": DEFAULT_UA})


@dataclass
class HttpResult:
    ok: bool
    status: int = 0
    text: str = ""
    error: str = ""
    error_type: str | None = None
    latency_ms: int = 0


def _decode(resp: "requests.Response", forced: str | None) -> str:
    """
    把响应体解码成文本。

    坑：很多网页的 Content-Type 不带 charset，requests 会按 HTTP 默认的
    ISO-8859-1 解码，于是 UTF-8 中文变成「æ´æ–°æ—¥å¿—」这种乱码——
    搜索能搜到、抓正文却全是乱码，排查起来非常费劲。
    所以：显式指定优先；声明是 ISO-8859-1 时改用内容推断，仍然失败再退回 utf-8。
    """
    if forced:
        return resp.content.decode(forced, errors="replace")

    enc = (resp.encoding or "").lower()
    if not enc or enc in ("iso-8859-1", "latin-1", "ascii"):
        try:
            enc = (resp.apparent_encoding or "").lower()
        except Exception:  # noqa: BLE001 - 推断失败无所谓，用兜底
            enc = ""
    return resp.content.decode(enc or "utf-8", errors="replace")


def request(
    method: str,
    url: str,
    *,
    params: dict | None = None,
    json_body: dict | None = None,
    headers: dict | None = None,
    encoding: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_RETRIES,
) -> HttpResult:
    merged = dict(headers or {})
    started = time.perf_counter()
    last_err = ""

    for attempt in range(retries + 1):
        try:
            resp = _SESSION.request(
                method, url, params=params, json=json_body,
                headers=merged or None, timeout=timeout,
            )
            latency = int((time.perf_counter() - started) * 1000)

            if resp.status_code >= 400:
                # 4xx/5xx 再重试多半还是同样结果，直接返回，避免拖慢演示。
                return HttpResult(ok=False, status=resp.status_code, error_type="exec_error",
                                  error=f"HTTP {resp.status_code}", latency_ms=latency)

            return HttpResult(ok=True, status=resp.status_code,
                              text=_decode(resp, encoding), latency_ms=latency)

        except requests.Timeout:
            last_err = "请求超时"
            if attempt < retries:
                time.sleep(0.3 * (attempt + 1))
            continue
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            _rebuild_session()
            if attempt < retries:
                time.sleep(0.3 * (attempt + 1))
            continue

    latency = int((time.perf_counter() - started) * 1000)
    error_type = "timeout" if last_err == "请求超时" else "exec_error"
    return HttpResult(ok=False, error_type=error_type, error=last_err, latency_ms=latency)


def get(url: str, **kwargs) -> HttpResult:
    return request("GET", url, **kwargs)


def post(url: str, **kwargs) -> HttpResult:
    return request("POST", url, **kwargs)
