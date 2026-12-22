"""把监管 HTML 切成带章节号的段落。脚注和导航不进正文。"""

from __future__ import annotations

import re
from lxml import html
from lxml.html import HtmlElement

from knowledge.sources import RAW, SOURCES

_WS = re.compile(r"[ \t]+\n|\n[ \t]+")
_GAP = re.compile(r"\n{3,}")
_SPACE = re.compile(r"[ \t]{2,}")


def _drop(node: HtmlElement, xpath: str) -> None:
    for el in node.xpath(xpath):
        parent = el.getparent()
        if parent is not None:
            parent.remove(el)


def _table_lines(table: HtmlElement) -> str:
    rows: list[str] = []
    for tr in table.xpath(".//tr"):
        cells = []
        for cell in tr.xpath("./th|./td"):
            cells.append(re.sub(r"\s+", " ", "".join(cell.itertext())).strip())
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _plain(node: HtmlElement) -> str:
    _drop(node, ".//script|.//style|.//noscript")
    _drop(node, './/details[contains(@class,"footnote")]')
    _drop(node, './/sup[contains(@class,"footnote")]')
    _drop(node, './/table[contains(@class,"footnote")]')
    for table in list(node.xpath(".//table")):
        lines = _table_lines(table)
        repl = html.Element("p")
        repl.text = lines
        parent = table.getparent()
        if parent is not None:
            parent.replace(table, repl)
    lines: list[str] = []
    blocks = node.xpath(".//h2|.//h3|.//h4|.//h5|.//p|.//li")
    if not blocks:
        raw = re.sub(r"\s+", " ", "".join(node.itertext())).strip()
        return raw
    for el in blocks:
        if el.xpath("ancestor::li") and el.tag != "li":
            continue
        text = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
        if text:
            lines.append(text)
    out: list[str] = []
    for line in lines:
        if out and out[-1] == line:
            continue
        out.append(line)
    return "\n".join(out).strip()


def _section(src: dict, para_id: str, heading: str, text: str) -> dict | None:
    text = _GAP.sub("\n\n", _SPACE.sub(" ", text)).strip()
    if len(text) < 40:
        return None
    anchor = para_id if re.fullmatch(r"\d+\.\d+", para_id or "") else ""
    url = src["url"] + (f"#{anchor}" if anchor else "")
    return {
        "source_id": src["id"],
        "regulator": src["regulator"],
        "family": src["family"],
        "inforce": src["inforce"],
        "published": src["published"],
        "title": src["title"],
        "url": url,
        "para_id": para_id,
        "heading": heading,
        "text": text,
    }


def _parse_bis(src: dict, doc: HtmlElement) -> list[dict]:
    heading = src["title"]
    rows: list[dict] = []
    for div in doc.xpath('//div[contains(@class,"framework-paragraph")]'):
        pid = (div.get("id") or "").strip()
        bodies = div.xpath('.//div[contains(@class,"paragraph-body")]')
        body = bodies[0] if bodies else div
        text = _plain(body)
        classes = body.get("class") or ""
        if pid.startswith("bf-header") or "h4" in classes.split():
            if text and len(text) < 180:
                heading = text
                continue
        if not pid:
            pid = f"h{len(rows)+1}"
        row = _section(src, pid, heading, text)
        if row:
            rows.append(row)
    return rows


def _parse_osfi(src: dict, doc: HtmlElement) -> list[dict]:
    nodes = doc.xpath(
        '//article[contains(@class,"guidance") and contains(@class,"full")]'
        '//div[contains(@class,"field--name-body")]'
    )
    if not nodes:
        return []
    body = nodes[0]
    _drop(body, ".//script|.//style|.//aside")
    heading = src["title"]
    bucket: list[str] = []
    rows: list[dict] = []
    part = 0

    def flush() -> None:
        nonlocal bucket, part
        text = "\n".join(bucket).strip()
        bucket = []
        if len(text) < 40:
            return
        part += 1
        row = _section(src, f"s{part}", heading, text)
        if row:
            rows.append(row)

    for el in body.xpath(".//h2|.//h3|.//h4|.//p|.//li|.//table"):
        if el.xpath("ancestor::table") and el.tag != "table":
            continue
        if el.xpath('ancestor::aside'):
            continue
        if el.tag in {"h2", "h3", "h4"}:
            flush()
            heading = re.sub(r"\s+", " ", "".join(el.itertext())).strip() or heading
            continue
        if el.tag == "table":
            text = _table_lines(el)
        else:
            text = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
        if text:
            bucket.append(text)
        if sum(len(x) for x in bucket) > 3500:
            flush()
    flush()
    return rows


def _parse_d457(src: dict, doc: HtmlElement) -> list[dict]:
    articles = doc.xpath("//article")
    node = articles[0] if articles else doc.xpath("//body")[0]
    text = _plain(node)
    # 出版页的导航很长，只留含标准说明的那几句。
    kept = []
    for line in text.split("\n"):
        low = line.lower()
        if any(k in low for k in ("replaces", "expected shortfall", "standardised", "january 2022", "january 2016", "internal model")):
            kept.append(line.strip())
    row = _section(src, "summary", "Publication summary", "\n".join(kept))
    return [row] if row else []


def parse_source(src: dict) -> list[dict]:
    path = RAW / src["file"]
    if not path.is_file():
        raise FileNotFoundError(f"缺少原文 {path}。先运行 python knowledge/build.py --fetch")
    doc = html.parse(str(path))
    root = doc.getroot()
    if src["id"] == "d457":
        return _parse_d457(src, root)
    if src["regulator"] == "OSFI":
        return _parse_osfi(src, root)
    return _parse_bis(src, root)


def parse_all() -> list[dict]:
    rows: list[dict] = []
    for src in SOURCES:
        got = parse_source(src)
        if not got:
            raise RuntimeError(f"{src['id']} 没有解析出段落")
        rows.extend(got)
    return rows
