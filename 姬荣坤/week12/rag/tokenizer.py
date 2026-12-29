"""轻量中文检索分词。

不依赖 jieba / 向量库：
  * 英文与数字：按单词保留，并把简单复数还原成单数；
  * 中文：按连续汉字段生成 1/2/3 字 n-gram；
  * 查询侧：去掉“为什么/是什么/请问”等问句噪声，并做少量领域同义词扩展。

对 42 页课程课件来说，字符 n-gram + BM25 足够稳定；同时不需要下载模型。
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable

_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")

# 查询句里常见但没有检索价值的词。按长度从长到短替换，避免拆坏长词。
_QUERY_NOISE = sorted(
    {
        "请告诉我", "告诉我", "帮我看看", "帮我看", "帮我查", "帮我", "我想知道",
        "想了解", "解释一下", "说明一下", "介绍一下", "告诉我一下", "请问", "请",
        "为什么", "是什么", "什么是", "怎么样", "怎么", "如何", "哪些", "哪个",
        "哪里", "哪种", "是否", "有什么", "有多少", "多少", "几个", "能否",
        "能不能", "可不可以", "是不是", "有没有", "这个", "那个", "这些",
        "那些", "我们", "你们", "他们", "根据", "资料", "课件", "ppt", "里面",
        "提到的", "中提到", "提到", "说了", "讲了", "内容是", "内容", "一下",
    },
    key=len,
    reverse=True,
)

# 单字停用词。只删单字，不删“无损/阈值/窗口”这类由单字组成的多字词。
_STOP_SINGLE = set(
    "的了是在和与及或有会能要就也都很把被对中上下里个一不没为这那我你它他她们"
    "吗呢吧啊让给做用到从向比更最还又再只等但而且所其之于以及并因故若则即可"
    "该此各每某些种样时后前内外间项条"
)

_QUERY_STOP_BIGRAMS = {
    "什么", "为什", "么是", "怎么", "如何", "哪些", "哪个", "是否", "可以",
    "请问", "告诉", "一下", "这个", "那个", "我们", "你们", "他们", "为什么",
    "是不是", "有没有", "能不能", "多少", "几个", "怎样", "以及", "如果",
    "因为", "所以", "然后", "但是", "而且", "或者", "还是", "就是", "只是",
    "不是", "没有", "不会", "不能", "需要", "应该", "可能", "一个", "一种",
    "对于", "关于", "通过", "进行", "用来", "一下", "里面", "资料", "课件",
}

# 领域同义词：查询里出现 key 时，追加右侧词，解决“重算/复用/命中”等说法差异。
SYNONYMS: dict[str, tuple[str, ...]] = {
    "kv": ("缓存", "cache", "前缀", "复用", "命中"),
    "cache": ("缓存", "kv", "前缀", "复用", "命中"),
    "缓存": ("kv", "cache", "前缀", "复用", "命中"),
    "前缀": ("稳定", "复用", "命中", "公共前缀"),
    "重算": ("复用", "命中", "计算", "prefill"),
    "prefill": ("预处理", "计算", "命中", "缓存"),
    "压缩": ("摘要", "summary", "compact", "总结"),
    "摘要": ("压缩", "summary", "总结"),
    "总结": ("摘要", "压缩", "概括"),
    "无损": ("句柄", "指针", "占位符", "回取", "recall_result", "外置"),
    "有损": ("摘要", "总结", "误差", "丢失"),
    "句柄": ("指针", "占位符", "句柄", "回取", "recall_result"),
    "记忆": ("上下文", "context", "窗口", "长期记忆"),
    "窗口": ("上下文", "context", "预算", "token"),
    "上下文": ("窗口", "context", "预算"),
    "长期记忆": ("markdown", "sqlite", "记忆库", "写入", "检索"),
    "工具": ("schema", "tool", "函数调用"),
    "技能": ("skill", "索引", "read_skill", "渐进式披露"),
    "提示词": ("prompt", "system", "常驻"),
    "会话": ("历史", "对话", "追加"),
    "漂移": ("认知", "偏差", "摘要", "误差"),
    "遗忘": ("过期", "删除", "冲突", "supersede"),
    "阈值": ("触发线", "触发", "80%", "余量"),
    "预算": ("token", "窗口", "预留"),
    "索引": ("目录", "披露", "常驻", "按需"),
}


def normalize_text(text: str) -> str:
    """全角转半角、小写化、压缩空白。"""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text or "")).lower()).strip()


def _expand_query(text: str) -> str:
    lowered = normalize_text(text)
    extras: list[str] = []
    for key, values in SYNONYMS.items():
        if key in lowered:
            extras.extend(values)
    if not extras:
        return lowered
    return lowered + " " + " ".join(extras)


def _remove_query_noise(text: str) -> str:
    cleaned = text
    for phrase in _QUERY_NOISE:
        cleaned = cleaned.replace(phrase, " ")
    return cleaned


def _stem_word(word: str) -> str:
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _raw_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _ASCII_WORD_RE.finditer(text):
        word = match.group(0)
        tokens.append(_stem_word(word))
    for match in _CJK_RE.finditer(text):
        chars = match.group(0)
        for n in (1, 2, 3):
            if len(chars) < n:
                continue
            for index in range(len(chars) - n + 1):
                tokens.append(chars[index:index + n])
    return tokens


def document_terms(text: str) -> Counter[str]:
    """文档侧词频：去掉高频单字停用词，保留中文 n-gram 与英文词。"""
    counts: Counter[str] = Counter()
    for token in _raw_tokens(normalize_text(text)):
        if len(token) == 1 and token in _STOP_SINGLE:
            continue
        counts[token] += 1
    return counts


def query_terms(query: str, expand: bool = True) -> Counter[str]:
    """查询侧词频：问句去噪 + 可选同义词扩展，再做 n-gram。"""
    text = normalize_text(query)
    text = _remove_query_noise(text)
    if expand:
        text = _expand_query(text)
    counts: Counter[str] = Counter()
    for token in _raw_tokens(text):
        if len(token) == 1 and token in _STOP_SINGLE:
            continue
        if token in _QUERY_STOP_BIGRAMS:
            continue
        counts[token] += 1
    return counts


def meaningful_query_terms(query: str, expand: bool = True) -> list[str]:
    """给前端/结果卡片展示的高价值查询词，优先多字词。"""
    counts = query_terms(query, expand=expand)
    terms = sorted(
        counts,
        key=lambda item: (len(item) >= 2, len(item), counts[item]),
        reverse=True,
    )
    return terms[:12]


def iter_terms(text: str) -> Iterable[str]:
    """兼容工具函数：返回文档词。"""
    return document_terms(text).keys()

