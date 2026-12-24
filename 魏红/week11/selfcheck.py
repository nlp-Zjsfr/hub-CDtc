"""
作业自检：不联网，检查技能的结构和脚本里「确定的那部分」逻辑。

检查四件事：
  1. 技能目录结构合法：SKILL.md 有 frontmatter，name / description 齐全，引用的文件都存在；
  2. 时间解析：RSS、Atom、36氪 的三种写法都能解析成同一个时刻；
  3. 解析 + 过滤 + 去重：用手写的小样本验证时间窗、关键词、重复条目；
  4. 渐进式披露的账：索引（name + description）比正文小多少。

用法：python selfcheck.py
"""

from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKILL_DIR = ROOT / "skills" / "ai-daily-news"
sys.path.insert(0, str(SKILL_DIR / "scripts"))

import collect_news as C  # noqa: E402

passed = 0
failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        passed += 1
        print(f"  ✓ {name}")
    else:
        failed += 1
        print(f"  ✗ {name}  {detail}")


def estimate_tokens(text: str) -> int:
    """粗估 token：中文 1.39 字/token，其余 2.86 字符/token（只用来比大小，不是精确值）。"""
    cjk = 0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            cjk += 1
    other = len(text) - cjk
    return int(cjk / 1.39 + other / 2.86)


# ── 1. 技能结构 ─────────────────────────────────────────────────────────────
print("[1] 技能目录结构")
skill_text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
match = re.match(r"^---\n(.*?)\n---\n(.*)$", skill_text, re.S)
check("SKILL.md 有 frontmatter", match is not None)
meta: dict[str, str] = {}
body = ""
if match:
    body = match.group(2)
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
check("name 是小写字母、数字、连字符", re.fullmatch(r"[a-z][a-z0-9-]{2,40}", meta.get("name", "")) is not None,
      meta.get("name", ""))
check("name 与目录名一致", meta.get("name") == SKILL_DIR.name)
check("description 不为空", len(meta.get("description", "")) > 0)
check("description 里写了触发场景（用户会说的话）", "日报" in meta.get("description", "")
      and "新闻" in meta.get("description", ""))
check("description 不超过 200 字（它每轮常驻，要短）", len(meta.get("description", "")) <= 200,
      str(len(meta.get("description", ""))))
referenced = re.findall(r"`((?:references|scripts)/[A-Za-z0-9_./-]+)`", body)
check("正文引用了 references 和 scripts", len(referenced) >= 3, str(referenced))
missing: list[str] = []
for relative in referenced:
    if not (SKILL_DIR / relative).exists():
        missing.append(relative)
check("正文引用的文件都存在", len(missing) == 0, str(missing))
for section in ("## 步骤", "## 红线", "## 自检", "## 常见坑"):
    check(f"正文有「{section[3:]}」一节", section in body)
check("正文不超过 120 行（细则放 references）", len(body.splitlines()) <= 120, str(len(body.splitlines())))

# ── 2. 时间解析 ─────────────────────────────────────────────────────────────
print("[2] 时间解析")
parser = C.FeedParser()
expected = datetime(2026, 12, 24, 10, 22, 58, tzinfo=timezone.utc)
check("RSS 写法（RFC822）", parser.parse_time("Thu, 24 Dec 2026 10:22:58 +0000") == expected)
check("RSS 写法（GMT）", parser.parse_time("Thu, 24 Dec 2026 10:22:58 GMT") == expected)
check("Atom 写法（Z 结尾）", parser.parse_time("2026-12-24T10:22:58Z") == expected)
check("Atom 写法（带时区）", parser.parse_time("2026-12-24T18:22:58+08:00") == expected)
check("36氪 写法（两个空格、时区无冒号）", parser.parse_time("2026-12-24 18:22:58  +0800") == expected)
check("解析不了返回 None", parser.parse_time("昨天下午") is None)
check("空串返回 None", parser.parse_time("") is None)

# ── 3. 解析、过滤、去重 ─────────────────────────────────────────────────────
print("[3] 解析、过滤、去重")
RSS_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>样本</title>
<item><title>某公司发布新一代大模型</title><link>https://example.com/a?f=rss</link>
  <pubDate>Thu, 24 Dec 2026 08:00:00 +0000</pubDate><description><![CDATA[<p>正文 A</p>]]></description></item>
<item><title>某公司发布新一代大模型！</title><link>https://example.com/a2</link>
  <pubDate>Thu, 24 Dec 2026 07:00:00 +0000</pubDate><description>重复报道</description></item>
<item><title>新款显示器开售 999 元</title><link>https://example.com/b</link>
  <pubDate>Thu, 24 Dec 2026 06:00:00 +0000</pubDate><description>内置 AI 画质引擎</description></item>
<item><title>Air Force shoots down drone</title><link>https://example.com/c</link>
  <pubDate>Thu, 24 Dec 2026 05:00:00 +0000</pubDate><description>x</description></item>
<item><title>三天前的 AI 旧闻</title><link>https://example.com/d</link>
  <pubDate>Mon, 21 Dec 2026 05:00:00 +0000</pubDate><description>x</description></item>
<item><title>没有时间的 AI 条目</title><link>https://example.com/e</link></item>
</channel></rss>"""
ATOM_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>样本</title>
<entry><title>OpenAI ships a new agent tool</title>
  <link rel="alternate" href="https://example.com/atom1"/>
  <published>2026-12-24T09:00:00Z</published><summary>hello</summary></entry>
</feed>"""

source = C.FeedSource("样本源", "local", need_keyword=True)
parsed = parser.parse_rss(RSS_SAMPLE, source)
check("RSS 解析出 5 条（没有时间的那条被丢掉）", len(parsed) == 5, str(len(parsed)))
check("CDATA 里的 HTML 标签被去掉", parsed[0].summary == "正文 A", parsed[0].summary)
atom = parser.parse_rss(ATOM_SAMPLE, C.FeedSource("Atom 源", "local"))
check("Atom 解析出 1 条，链接取自 href", len(atom) == 1 and atom[0].url == "https://example.com/atom1")
check("格式坏掉的 XML 返回空列表而不是抛异常", parser.parse_rss("<rss><item>", source) == [])

topic = C.TopicFilter(C.AI_KEYWORDS)
check("标题带「大模型」→ 是 AI 新闻", topic.is_ai(parsed[0]))
check("只有摘要里提到 AI 的显示器促销 → 不算", not topic.is_ai(parsed[2]))
check("Air Force 不会被 AI 这个词误命中", not topic.is_ai(parsed[3]))
check("英文整词 AI 能命中", topic.is_ai(C.NewsItem("The great AI freakout", "u", "s", expected)))

deduper = C.Deduper()
check("标题只差一个感叹号 → 判为重复", deduper.similarity(parsed[0].title, parsed[1].title) >= 0.6)
check("两条不同的新闻 → 不判重复", deduper.similarity(parsed[0].title, parsed[2].title) < 0.6)


class FakeOffline:
    """把上面的样本当成「本地保存的源」喂给收集器。"""

    def fetch_by_name(self, name: str):
        if name == "样本源":
            return RSS_SAMPLE, ""
        if name == "Atom 源":
            return ATOM_SAMPLE, ""
        return "", "本地没有这个源的样本"


now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
sources = [source, C.FeedSource("Atom 源", "local"), C.FeedSource("坏掉的源", "local")]
collector = C.NewsCollector(sources, hours=24, now=now, offline=FakeOffline())
items = collector.collect()
titles = [item.title for item in items]
check("最终留下 2 条（去重、去旧闻、去无关之后）", len(items) == 2, str(titles))
check("按时间从新到旧排序", items[0].published >= items[1].published)
report = {row["source"]: row for row in collector.report}
check("源状态：样本源 解析 5 / 时间窗内 4 / 留下 2",
      (report["样本源"]["parsed"], report["样本源"]["in_window"], report["样本源"]["kept"]) == (5, 4, 2),
      str(report["样本源"]))
check("坏掉的源被记成失败，而不是让整个收集中断", report["坏掉的源"]["ok"] is False)

# ── 4. 渐进式披露的账 ───────────────────────────────────────────────────────
print("[4] 渐进式披露的账（粗估 token）")
index_line = f"- {meta.get('name', '')}：{meta.get('description', '')}"
index_tokens = estimate_tokens(index_line)
body_tokens = estimate_tokens(body)
reference_tokens = 0
for path in sorted((SKILL_DIR / "references").glob("*.md")):
    reference_tokens += estimate_tokens(path.read_text(encoding="utf-8"))
script_tokens = estimate_tokens((SKILL_DIR / "scripts" / "collect_news.py").read_text(encoding="utf-8"))
print(f"    第一层 索引（常驻）      ≈ {index_tokens} tokens")
print(f"    第二层 正文（触发才读）  ≈ {body_tokens} tokens")
print(f"    第三层 references        ≈ {reference_tokens} tokens")
print(f"    第三层 scripts（只运行，不进窗口）≈ {script_tokens} tokens")
check("索引比正文小一个量级（至少 5 倍）", body_tokens >= index_tokens * 5,
      f"{index_tokens} vs {body_tokens}")
check("细则在 references 里，而不是全堆在正文", reference_tokens > 0)

print(f"\n结果：{passed} 通过 / {failed} 失败")
raise SystemExit(0 if failed == 0 else 1)
