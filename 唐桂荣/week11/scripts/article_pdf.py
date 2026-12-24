#!/usr/bin/env python3
"""Extract article text, review structured JSON, then typeset a local PDF."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import html as html_std
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
MAX_BYTES = 12 * 1024 * 1024


class ArticleError(Exception):
    pass


def clean(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")


def text_of(node):
    return clean("".join(node.itertext()))


def fetch(url):
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        raise ArticleError("只接受 http/https 链接")
    request = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
    })
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            final = response.geturl()
            if urllib.parse.urlparse(final).scheme not in ("http", "https"):
                raise ArticleError("重定向目标不是网页")
            mime = response.headers.get_content_type()
            if mime not in ("text/html", "application/xhtml+xml", "text/plain"):
                raise ArticleError(f"链接返回 {mime}，不是可直接提取的文章 HTML")
            raw = response.read(MAX_BYTES + 1)
            charset = response.headers.get_content_charset()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ArticleError(f"网页获取失败：{error}；可改用已打开的浏览器或用户提供的正文") from error
    if len(raw) > MAX_BYTES:
        raise ArticleError("网页超过 12 MB，未继续读取；请从浏览器提取正文")
    if not charset:
        match = re.search(br'charset\s*=\s*["\x27]?([\w-]+)', raw[:5000], re.I)
        charset = match[1].decode("ascii", "ignore") if match else "utf-8"
    try:
        return raw.decode(charset), final
    except (UnicodeDecodeError, LookupError):
        for fallback in ("utf-8", "gb18030"):
            try:
                return raw.decode(fallback), final
            except UnicodeDecodeError:
                pass
        raise ArticleError("网页字符编码无法可靠识别，请改用浏览器正文")


def metadata(doc, markup):
    def first(xpath):
        for item in doc.xpath(xpath):
            value = clean(item if isinstance(item, str) else text_of(item))
            if value:
                return value
        return ""
    title = first('//*[@id="activity-name" or @id="js_title"]') or first('//article//h1 | //main//h1')
    title = title or first('//meta[@property="og:title"]/@content') or first('//h1') or first('//title')
    author = first('//*[@id="js_author_name"]') or first('//meta[@name="author"]/@content')
    account = first('//*[@id="js_name"]')
    published = first('//meta[@property="article:published_time"]/@content | //time/@datetime')
    structured_body = ""
    for script in doc.xpath('//script[@type="application/ld+json"]/text()'):
        try:
            payload = json.loads(script)
        except (json.JSONDecodeError, ValueError):
            continue
        stack = payload if isinstance(payload, list) else [payload]
        while stack:
            item = stack.pop()
            if not isinstance(item, dict):
                continue
            stack.extend(item.get("@graph", []))
            kinds = item.get("@type", [])
            kinds = [kinds] if isinstance(kinds, str) else kinds
            if not any(k in ("Article", "NewsArticle", "BlogPosting", "Report", "ScholarlyArticle") for k in kinds):
                continue
            title = title or clean(item.get("headline"))
            published = published or clean(item.get("datePublished"))
            aa = item.get("author", [])
            aa = aa if isinstance(aa, list) else [aa]
            author = author or "、".join(clean(x.get("name", "")) if isinstance(x, dict) else clean(x) for x in aa)
            structured_body = structured_body or item.get("articleBody", "")
    if not published:
        match = re.search(r'\b(?:createTime|publish_time)\s*[:=]\s*["\x27](\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:\s+\d{1,2}:\d{2})?)["\x27]', markup)
        if match:
            published = match[1]
    if not published:
        match = re.search(r'\b(?:var\s+)?ct\s*=\s*["\x27]?(\d{10})\b', markup)
        if match:
            published = dt.datetime.fromtimestamp(int(match[1]), dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d")
    return {"title": title, "author": author, "account": account, "published": published}, structured_body


def prune(node):
    for child in list(node.iterdescendants()):
        if child.getparent() is None:
            continue
        tag = child.tag.lower() if isinstance(child.tag, str) else ""
        if not tag:
            child.drop_tree()
            continue
        marker = ((child.get("id") or "") + " " + (child.get("class") or "")).lower()
        hidden = child.get("aria-hidden") == "true" or child.get("hidden") is not None
        style = re.sub(r"\s+", "", child.get("style", "").lower())
        hidden = hidden or "display:none" in style or "visibility:hidden" in style
        clutter = re.search(r'(?:^|[\s_-])(?:comments?|related|recommendations?|share|social|subscribe|newsletter|advertisement|ad-banner|rich_media_tool|qr_code)(?:$|[\s_-])', marker)
        if tag in ("script", "style", "noscript", "nav", "footer", "aside", "form", "button", "input", "iframe", "svg", "canvas") or hidden or clutter:
            child.drop_tree()


def extract_blocks(root):
    blocks = []
    block_tags = {"p", "div", "section", "article", "main", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "ul", "ol", "li", "pre", "table", "hr", "figure", "figcaption", "header", "dl", "dt", "dd"}

    def append(kind, value, **kwargs):
        value = "\n".join(clean(line) for line in value.split("\uf8ff")) if kind != "code" else value.strip("\n")
        value = value.strip()
        if value:
            blocks.append(dict(type=kind, text=value, **kwargs))

    def visit(node, level=0, ordered=False, number=1):
        tag = node.tag.lower() if isinstance(node.tag, str) else ""
        if tag in ("img", "video", "audio", "source", "picture"):
            return
        if tag == "table":
            rows = [[text_of(cell) for cell in row.xpath('./th | ./td')] for row in node.xpath('.//tr')]
            rows = [r for r in rows if r]
            if rows:
                blocks.append({"type": "table", "rows": rows, "header": bool(node.xpath('.//tr[1]/th'))})
            return
        if tag == "pre":
            append("code", "".join(node.itertext()))
            return
        if tag == "hr":
            blocks.append({"type": "hr"})
            return
        if tag in ("ul", "ol"):
            try:
                start = int(node.get("start", "1"))
            except ValueError:
                start = 1
            for i, child in enumerate(node):
                if child.tag == "li":
                    visit(child, level, tag == "ol", start + i)
            return
        if tag == "li":
            clone = copy.deepcopy(node)
            for nested in clone.xpath('.//ul | .//ol'):
                nested.drop_tree()
            append("li", text_of(clone), level=level, ordered=ordered, number=number)
            for nested in node.xpath('./ul | ./ol'):
                visit(nested, level + 1)
            return
        if tag == "blockquote":
            append("quote", text_of(node))
            return
        if re.fullmatch(r'h[1-6]', tag):
            append("heading", text_of(node), level=int(tag[1]))
            return
        if not any(isinstance(c.tag, str) and c.tag.lower() in block_tags for c in node):
            # BR separates explicit lines; inline spans remain in their source order.
            clone = copy.deepcopy(node)
            for br in clone.xpath('.//br'):
                br.tail = "\uf8ff" + (br.tail or "")
            append("p", "".join(clone.itertext()))
            return
        buffer = [node.text or ""]
        for child in node:
            child_tag = child.tag.lower() if isinstance(child.tag, str) else ""
            if child_tag in block_tags:
                append("p", "".join(buffer)); buffer = []
                visit(child, level)
            elif child_tag == "br":
                buffer.append("\uf8ff")
            elif child_tag not in ("img", "video", "audio", "source", "picture"):
                buffer.append("".join(child.itertext()))
            buffer.append(child.tail or "")
        append("p", "".join(buffer))

    visit(root)
    return blocks


def extract(markup, source_url, final_url=None):
    from lxml import html
    from lxml.etree import ParserError
    try:
        doc = html.fromstring(markup, parser=html.HTMLParser(no_network=True, recover=True))
    except (ValueError, TypeError, ParserError) as error:
        raise ArticleError(f"HTML 无法解析：{error}") from error
    meta, json_body = metadata(doc, markup)
    wx = urllib.parse.urlparse(final_url or source_url).hostname == "mp.weixin.qq.com"
    roots = doc.xpath('//*[@id="js_content"]')
    method = "wechat-js-content" if roots else "semantic-dom"
    if wx and not roots:
        raise ArticleError("微信页面没有 js_content 正文，可能是验证、登录、失效或访问受限；请在浏览器中检查")
    if not roots:
        candidates = doc.xpath('//article | //main | //*[@role="main"] | //*[@id="content" or @id="article-content" or @id="content_views"] | //*[contains(concat(" ", normalize-space(@class), " "), " post-content ") or contains(concat(" ", normalize-space(@class), " "), " entry-content ") or contains(concat(" ", normalize-space(@class), " "), " article-body ")]')
        scored = []
        for candidate in candidates:
            clone = copy.deepcopy(candidate); prune(clone)
            size = len(text_of(clone))
            link_size = sum(len(text_of(a)) for a in clone.xpath('.//a'))
            score = size - link_size * 1.5 + 50 * len(clone.xpath('.//p'))
            scored.append((score, candidate))
        if scored:
            roots = [max(scored, key=lambda pair: pair[0])[1]]
    warnings = []
    if not roots and json_body and isinstance(json_body, str):
        blocks = [{"type": "p", "text": clean(x)} for x in re.split(r'\n+', json_body) if clean(x)]
        images = 0
        method = "json-ld-articleBody"
        warnings.append("正文来自网页结构化 articleBody；需检查与浏览器可见正文是否一致")
    else:
        if not roots:
            roots = doc.xpath('//body') or [doc]
            method = "body-fallback"
            warnings.append("未识别到独立正文容器；必须人工核对是否混入导航、广告、评论")
        root = copy.deepcopy(roots[0]); prune(root)
        images = len(root.xpath('.//img'))
        blocks = extract_blocks(root)
    title_key = clean(meta["title"])
    while blocks and blocks[0].get("type") in ("heading", "p") and clean(blocks[0].get("text")) == title_key:
        blocks.pop(0)
    text_count = sum(len(b.get("text", "")) + sum(len(c) for row in b.get("rows", []) for c in row) for b in blocks)
    if text_count < 80:
        raise ArticleError("提取正文少于 80 字，可能为空壳、验证页或极短文章；请从浏览器核对后导入正文")
    if not meta["title"]:
        warnings.append("网页没有可靠标题，需要从原文核实或由用户命名")
    if images:
        warnings.append(f"原正文容器含 {images} 个图片元素；当前只提取文字，图片及其中的文字未收录")
    return dict(meta, schema_version=1, source_url=source_url, final_url=final_url or source_url,
                retrieved_at=now(), extraction={"method": method, "warnings": warnings, "text_characters": text_count, "image_elements": images}, blocks=blocks)


def load_article(path):
    article = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(article, dict) or not isinstance(article.get("blocks"), list):
        raise ArticleError("输入必须是带 blocks 数组的文章 JSON，不能把错误页或未验证 HTML 当作正文")
    if not clean(article.get("title")):
        raise ArticleError("请先核实并填写文章 title")
    if not article["blocks"]:
        raise ArticleError("正文 blocks 为空")
    for block in article["blocks"]:
        if block.get("type") not in {"p", "heading", "quote", "li", "code", "table", "hr"}:
            raise ArticleError(f"不支持的正文类型：{block.get('type')}")
    return article


def font_path(custom=None):
    options = [custom] if custom else []
    options += ["/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "C:/Windows/Fonts/msyh.ttf", "/usr/share/fonts/truetype/arphic/uming.ttf"]
    for option in options:
        if option and Path(option).is_file():
            return option
    raise ArticleError("找不到可嵌入的中文 TrueType 字体，请通过 --font 指定覆盖正文字符的 .ttf 文件")


def render(article, output, custom_font=None):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import HRFlowable, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

    path = Path(output)
    if path.suffix.lower() != ".pdf":
        raise ArticleError("--output 必须以 .pdf 结尾")
    if path.exists():
        raise ArticleError("目标 PDF 已存在，请换文件名；不会覆盖已有文件")
    path.parent.mkdir(parents=True, exist_ok=True)
    font = font_path(custom_font)
    registered_font = TTFont("ArticleCJK", font)
    pdfmetrics.registerFont(registered_font)
    missing = set()

    def safe_text(value):
        result = []
        for char in str(value or ""):
            if char in "\n\r\t" or ord(char) in registered_font.face.charToGlyph:
                result.append(char)
            else:
                missing.add(ord(char))
                result.append(f"[U+{ord(char):04X}]")
        return "".join(result)
    ink, muted, rule = colors.HexColor("#202A35"), colors.HexColor("#637182"), colors.HexColor("#D7DEE6")
    common = dict(fontName="ArticleCJK", textColor=ink, alignment=TA_LEFT, wordWrap="CJK", splitLongWords=True, allowWidows=0, allowOrphans=0)
    body = ParagraphStyle("ArticleBody", fontSize=11, leading=19.5, spaceAfter=8, **common)
    title = ParagraphStyle("ArticleTitle", fontSize=23, leading=32, spaceAfter=14, **common)
    meta = ParagraphStyle("ArticleMeta", fontName="ArticleCJK", fontSize=8.5, leading=14, textColor=muted, spaceAfter=5, wordWrap="CJK")
    heads = {i: ParagraphStyle(f"Heading{i}", fontSize=16 if i <= 2 else 13, leading=23 if i <= 2 else 20, spaceBefore=16, spaceAfter=8, keepWithNext=True, **common) for i in range(1,7)}
    quote = ParagraphStyle("Quote", parent=body, fontSize=10.5, leading=18.5, leftIndent=12, rightIndent=12, borderPadding=8, backColor=colors.HexColor("#F2F5F8"), spaceBefore=4, spaceAfter=12)
    code = ParagraphStyle("Code", fontName="ArticleCJK", fontSize=8, leading=12, leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=10, textColor=ink)
    cell = ParagraphStyle("Cell", parent=body, fontSize=9, leading=14, spaceAfter=0, allowWidows=1, allowOrphans=1)
    note = ParagraphStyle("Note", parent=meta, spaceBefore=8)
    usable_width = A4[0] - 48 * mm
    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=24*mm, leftMargin=24*mm, topMargin=24*mm, bottomMargin=23*mm,
                            title=article["title"], author=article.get("author") or article.get("account") or "", subject=article.get("source_url", ""))

    def plain(value):
        # Source markup never becomes reportlab instructions or remote resources.
        return escape(safe_text(value)).replace("\n", "<br/>")

    story = [Paragraph(plain(article["title"]), title)]
    details = []
    if article.get("author"):
        details.append("作者：" + article["author"])
    if article.get("account"):
        details.append("来源账号：" + article["account"])
    if article.get("published"):
        details.append("原文日期：" + article["published"])
    if details:
        story.append(Paragraph(plain("  ·  ".join(details)), meta))
    source_url = article.get("source_url", "")
    parsed = urllib.parse.urlparse(source_url)
    if parsed.scheme in ("http", "https"):
        href = escape(source_url, {'"': '&quot;'})
        story.append(Paragraph(f'原文：<link href="{href}" color="#346389">{plain(parsed.netloc)} · 查看原文</link>', meta))
    story += [HRFlowable(width="100%", thickness=0.6, color=rule, spaceBefore=8, spaceAfter=18)]
    for block in article["blocks"]:
        kind = block["type"]
        text = block.get("text", "")
        if kind == "p":
            story.append(Paragraph(plain(text), body))
        elif kind == "heading":
            level = max(1,min(6,int(block.get("level",2))))
            story.append(Paragraph(plain(text), heads[level]))
        elif kind == "quote":
            story.append(Paragraph(plain(text), quote))
        elif kind == "li":
            level = max(0,min(8,int(block.get("level",0))))
            marker = f"{block.get('number',1)}." if block.get("ordered") else "•"
            style = ParagraphStyle(f"List{level}", parent=body, leftIndent=14+level*14, firstLineIndent=-12, spaceAfter=5)
            story.append(Paragraph(plain(marker + "  " + text), style))
        elif kind == "code":
            story.append(Preformatted(safe_text(text), code, maxLineLength=65, splitChars=" ", newLineChars="  "))
        elif kind == "hr":
            story.append(HRFlowable(width="100%", thickness=0.5, color=rule, spaceBefore=10, spaceAfter=12))
        elif kind == "table":
            rows = block.get("rows", [])
            if not rows:
                continue
            cols = max(len(r) for r in rows)
            if cols > 5:
                # Text export keeps wide tables readable without shrinking to illegibility.
                for row in rows:
                    story.append(Paragraph(plain(" | ".join(row)), body))
                continue
            values = [[Paragraph(plain(r[i] if i < len(r) else ""), cell) for i in range(cols)] for r in rows]
            table = Table(values, colWidths=[usable_width/cols]*cols, repeatRows=1 if block.get("header") else 0, hAlign="LEFT", splitByRow=1, splitInRow=1)
            styles = [("VALIGN",(0,0),(-1,-1),"TOP"),("BOX",(0,0),(-1,-1),0.5,rule),("INNERGRID",(0,0),(-1,-1),0.3,rule),("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]
            if block.get("header"):
                styles.append(("BACKGROUND",(0,0),(-1,0),colors.HexColor("#EEF2F6")))
            table.setStyle(TableStyle(styles))
            story += [table, Spacer(1,10)]
    omissions = [w for w in article.get("extraction",{}).get("warnings",[]) if "图片" in w]
    if omissions:
        story += [Spacer(1,10), HRFlowable(width="100%",thickness=0.4,color=rule), Paragraph(plain("导出说明：" + "；".join(omissions)),note)]
    footer_title = safe_text(article["title"][:30] + ("…" if len(article["title"])>30 else ""))
    if missing:
        codes = ", ".join(f"U+{n:04X}" for n in sorted(missing))
        story.append(Paragraph(plain("字符说明：当前字体未覆盖的字符已用 Unicode 编号明确标记，未静默删去。编号：" + codes),note))

    def furniture(canvas, document):
        canvas.saveState()
        width,height=A4
        canvas.setFont("ArticleCJK",8)
        canvas.setFillColor(muted)
        canvas.drawString(24*mm,height-14*mm,"文章存档")
        canvas.setStrokeColor(rule);canvas.setLineWidth(0.4)
        canvas.line(24*mm,17*mm,width-24*mm,17*mm)
        canvas.drawString(24*mm,11.5*mm,footer_title[:65])
        canvas.drawRightString(width-24*mm,11.5*mm,str(document.page))
        canvas.restoreState()
    try:
        doc.build(story,onFirstPage=furniture,onLaterPages=furniture)
    except Exception:
        if path.exists():
            path.unlink()
        raise
    return {"pdf":str(path.resolve()),"bytes":path.stat().st_size,"font":font,"blocks":len(article["blocks"]),"unsupported_glyphs":[f"U+{n:04X}" for n in sorted(missing)]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("extract");p.add_argument("url");p.add_argument("--output",required=True)
    p=sub.add_parser("extract-html");p.add_argument("html");p.add_argument("--source-url",required=True);p.add_argument("--output",required=True)
    p=sub.add_parser("render");p.add_argument("json");p.add_argument("--output",required=True);p.add_argument("--font")
    sub.add_parser("doctor")
    args=parser.parse_args()
    try:
        if args.command=="doctor":
            import lxml, PIL, reportlab
            result={"python":sys.executable,"lxml":lxml.__version__,"Pillow":PIL.__version__,"reportlab":reportlab.Version,"font":font_path(),"status":"ready"}
        elif args.command=="render":
            result=render(load_article(args.json),args.output,args.font)
        else:
            target=Path(args.output)
            if target.exists():raise ArticleError("目标 JSON 已存在，请换文件名")
            if args.command=="extract":
                markup,final=fetch(args.url);article=extract(markup,args.url,final)
            else:
                markup=Path(args.html).read_text(encoding="utf-8");article=extract(markup,args.source_url)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(article,ensure_ascii=False,indent=2),encoding="utf-8")
            result={"json":str(target.resolve()),"title":article["title"],"blocks":len(article["blocks"]),"extraction":article["extraction"],"next":"review JSON and compare source, then render"}
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (ArticleError,ValueError,OSError,ImportError) as error:
        print(json.dumps({"status":"needs_attention","error":str(error)},ensure_ascii=False),file=sys.stderr)
        raise SystemExit(2)


if __name__=="__main__":
    main()
