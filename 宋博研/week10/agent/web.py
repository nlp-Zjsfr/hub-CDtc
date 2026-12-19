"""联网能力实现：web_search（Bing HTML 解析）+ read_page（网页正文提取）。"""
import base64
import html
import re
import urllib.parse
from html.parser import HTMLParser

import requests

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
HEADERS = {"User-Agent": USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9"}
TIMEOUT = 15

_ITEM_RE = re.compile(r'<li[^>]*class="b_algo"[^>]*>.*?</li>', re.S)
_TITLE_RE = re.compile(r'<h2[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_SNIPPET_RE = re.compile(r"<p[^>]*>(.*?)</p>", re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _clean(text: str) -> str:
    """去标签、反转义、压缩空白。"""
    return _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", text or ""))).strip()


def _decode_bing_url(href: str) -> str:
    """Bing 的跳转链接 https://www.bing.com/ck/a?...&u=a1<base64> 解出真实 URL。"""
    href = html.unescape(href or "")
    if "bing.com/ck/a" not in href:
        return href
    params = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
    u = params.get("u", [""])[0]
    if u.startswith("a1"):
        b = u[2:]
        b += "=" * (-len(b) % 4)
        try:
            return base64.urlsafe_b64decode(b).decode("utf-8", "ignore")
        except Exception:
            return href
    return href


def parse_bing_html(page_html: str, max_results: int = 5) -> list[dict]:
    """从 Bing 搜索结果页的 HTML 里解析出 [{title, url, snippet}]。"""
    out: list[dict] = []
    for item in _ITEM_RE.findall(page_html or ""):
        m = _TITLE_RE.search(item)
        if not m:
            continue
        url = _decode_bing_url(m.group(1))
        title = _clean(m.group(2))
        sm = _SNIPPET_RE.search(item)
        snippet = _clean(sm.group(1)) if sm else ""
        out.append({"title": title, "url": url, "snippet": snippet})
        if len(out) >= max_results:
            break
    return out


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """联网搜索：抓 Bing 的 HTML 结果页并解析。"""
    max_results = max(1, min(int(max_results or 5), 10))
    resp = requests.get(
        "https://www.bing.com/search",
        params={"q": query, "setlang": "zh-Hans"},
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return parse_bing_html(resp.text, max_results=max_results)


class _TextExtractor(HTMLParser):
    """把 HTML 转成纯文本，跳过 script / style / noscript，同时记录 <title>。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.parts: list[str] = []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript"):
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif self._skip == 0:
            t = data.strip()
            if t:
                self.parts.append(t)


def html_to_text(page_html: str) -> tuple[str, str]:
    """HTML → (title, 正文纯文本)。"""
    parser = _TextExtractor()
    parser.feed(page_html or "")
    parser.close()
    text = "\n".join(parser.parts)
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return parser.title.strip(), text


def fetch_page(url: str, max_chars: int = 4000) -> dict:
    """读取网页正文，返回 {ok, url, title, text, error}。只接受 http/https。"""
    if not url or not url.startswith(("http://", "https://")):
        return {"ok": False, "url": url, "title": "", "text": "", "error": "只支持 http/https 链接"}
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
    except Exception as e:  # 网络错误、超时、4xx/5xx 都变成结构化结果
        return {"ok": False, "url": url, "title": "", "text": "", "error": f"{type(e).__name__}: {e}"}

    if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding or "utf-8"
    ctype = (resp.headers.get("content-type") or "").lower()
    if "html" in ctype or resp.text.lstrip().startswith("<"):
        title, text = html_to_text(resp.text)
    else:
        title, text = "", resp.text.strip()
    max_chars = max(200, min(int(max_chars or 4000), 20000))
    return {
        "ok": True,
        "url": resp.url,
        "title": title,
        "text": text[:max_chars],
        "error": "",
    }
