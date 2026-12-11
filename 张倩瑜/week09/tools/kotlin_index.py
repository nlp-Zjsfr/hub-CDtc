"""
Kotlin 源码索引：只服务「点名一个 class」的查询。

不做全仓库数据流。class 对不上就返回候选，不拿别的 class 顶替。
解析器覆盖本仓库实际写法：class / data class / interface / object、
主构造里的 val、fun 块、表达式体、局部 val。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from common.paths import repo_source_roots

_SKIP = {
    "val", "var", "fun", "class", "return", "if", "else", "when", "true", "false",
    "null", "this", "super", "in", "is", "as", "object", "interface", "override",
    "private", "public", "internal", "protected", "import", "package", "data",
    "companion", "init", "constructor", "get", "set", "by", "where", "typeof",
    "typealias", "operator", "infix", "inline", "it", "for", "while", "do", "try",
    "catch", "finally", "throw", "break", "continue", "object", "enum", "sealed",
    "annotation", "file", "field", "param", "setparam", "property", "receiver",
    "Double", "Int", "Long", "String", "Boolean", "List", "Map", "Set", "Unit",
    "BigDecimal", "RoundingMode", "Locale", "Money", "maxOf", "minOf", "abs",
    "sqrt", "exp", "ln", "ceil", "require", "check", "error", "TODO", "listOf",
    "mapOf", "emptyList", "toInt", "toDouble", "toString", "toPlainString",
    "coerceAtLeast", "roundToInt", "format", "of", "copy", "amount", "signum",
    "isFinite", "average", "sumOf", "sortedDescending", "take", "map", "let",
    "also", "apply", "run", "with",
}

_IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_DECL = re.compile(
    r"^(?:@\w+(?:\([^)]*\))?\s*)*(?:data\s+|enum\s+|sealed\s+)?(?:class|interface|object)\s+(\w+)",
    re.M,
)


@dataclass
class MethodInfo:
    name: str
    params: list[str]
    body: str
    expression: bool
    locals: list[tuple[str, str]] = field(default_factory=list)
    returns: list[str] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)


@dataclass
class ClassInfo:
    name: str
    kind: str
    file: str
    package: str
    fields: list[str]
    methods: list[MethodInfo]
    header: str


def _mask(src: str) -> str:
    """把注释和字符串换成空格，括号配对才不会被字面量带偏。"""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if src[k] != "\n":
                    out[k] = " "
            i = j
            continue
        if src[i] in "\"'":
            q = src[i]
            if src.startswith('"""', i):
                j = src.find('"""', i + 3)
                j = n if j < 0 else j + 3
            else:
                j = i + 1
                while j < n and src[j] != q:
                    if src[j] == "\\":
                        j += 1
                    j += 1
                j = min(n, j + 1)
            for k in range(i, j):
                if src[k] != "\n":
                    out[k] = " "
            i = j
            continue
        i += 1
    return "".join(out)


def _match_brace(masked: str, open_at: int) -> int:
    depth = 0
    for i in range(open_at, len(masked)):
        if masked[i] == "{":
            depth += 1
        elif masked[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(masked) - 1


def _match_paren(masked: str, open_at: int) -> int:
    depth = 0
    for i in range(open_at, len(masked)):
        if masked[i] == "(":
            depth += 1
        elif masked[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return len(masked) - 1


def _params(header: str) -> list[str]:
    names = []
    for part in header.split(","):
        part = part.strip().lstrip("*")
        part = re.sub(r"^(?:val|var)\s+", "", part)
        part = re.sub(r"^(?:private|public|internal|protected|override)\s+", "", part)
        m = re.match(r"([A-Za-z_]\w*)\s*:", part)
        if m and m.group(1) not in _SKIP:
            names.append(m.group(1))
    return names


def _idents(expr: str, allowed: set[str] | None = None) -> list[str]:
    seen, out = set(), []
    for tok in _IDENT.findall(expr):
        if tok in _SKIP or tok in seen:
            continue
        if allowed is not None and tok not in allowed:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def _dotted(expr: str, roots: set[str]) -> list[str]:
    """market.spot.amount.toDouble() 收成 market.spot。根必须是参数或字段。"""
    found = []
    for m in re.finditer(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)", expr):
        parts = m.group(1).split(".")
        if parts[0] not in roots:
            continue
        kept = [parts[0]]
        for seg in parts[1:]:
            if seg in _SKIP:
                break
            kept.append(seg)
        if len(kept) >= 2:
            path = ".".join(kept)
            if path not in found:
                found.append(path)
    return found


def _locals_and_flow(body: str, params: list[str], fields: list[str]) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    masked = _mask(body)
    roots = set(params) | set(fields)
    known = set(roots)
    locals_: list[tuple[str, str]] = []
    inputs: list[str] = []
    returns: list[str] = []

    def absorb(expr: str) -> None:
        for name in _idents(expr, roots):
            if name not in inputs:
                inputs.append(name)
        for path in _dotted(expr, roots):
            if path not in inputs:
                inputs.append(path)

    i = 0
    while i < len(body):
        m = re.search(r"\b(?:val|var)\s+([A-Za-z_]\w*)\b", masked[i:])
        r = re.search(r"\breturn\b", masked[i:])
        nxt = []
        if m:
            nxt.append((i + m.start(), "val", m))
        if r:
            nxt.append((i + r.start(), "ret", r))
        if not nxt:
            break
        pos, kind, hit = min(nxt, key=lambda x: x[0])
        if kind == "ret":
            expr, end = _read_expr(body, masked, pos + len("return"))
            absorb(expr)
            for name in _idents(expr, known | {n for n, _ in locals_}):
                if name not in returns:
                    returns.append(name)
            i = end
            continue
        name = hit.group(1)
        eq = masked.find("=", pos)
        brace = masked.find("{", pos)
        if eq < 0 or (brace >= 0 and brace < eq and brace < pos + 80):
            i = pos + hit.end() - hit.start()
            continue
        expr, end = _read_expr(body, masked, eq + 1)
        locals_.append((name, " ".join(expr.split())))
        absorb(expr)
        known.add(name)
        i = end
    return locals_, inputs, returns


def _read_expr(src: str, masked: str, start: int) -> tuple[str, int]:
    i = start
    n = len(src)
    while i < n and masked[i] in " \t\r\n":
        i += 1
    if i < n and masked[i] == "{":
        end = _match_brace(masked, i)
        return src[i:end + 1], end + 1
    depth_paren = depth_brace = 0
    j = i
    while j < n:
        c = masked[j]
        if c == "(":
            depth_paren += 1
        elif c == ")":
            depth_paren -= 1
        elif c == "{":
            depth_brace += 1
        elif c == "}":
            if depth_brace == 0 and depth_paren == 0:
                break
            depth_brace -= 1
        elif c == "\n" and depth_paren == 0 and depth_brace == 0:
            break
        j += 1
    return src[i:j].strip(), j


def _parse_methods(body: str, fields: list[str]) -> list[MethodInfo]:
    masked = _mask(body)
    methods = []
    for m in re.finditer(r"\bfun\s+([A-Za-z_]\w*)\s*\(", masked):
        name = m.group(1)
        paren = masked.find("(", m.end() - 1)
        pend = _match_paren(masked, paren)
        params = _params(body[paren + 1:pend])
        k = pend + 1
        while k < len(masked) and masked[k] in " \t\r\n":
            k += 1
        if k < len(masked) and masked[k] == ":":
            k += 1
            while k < len(masked) and masked[k] not in "={":
                k += 1
        if k < len(masked) and masked[k] == "{":
            bend = _match_brace(masked, k)
            raw = body[k + 1:bend]
            expression = False
        elif k < len(masked) and masked[k] == "=":
            raw, _ = _read_expr(body, masked, k + 1)
            expression = True
        else:
            raw, expression = "", False
        locals_, inputs, returns = _locals_and_flow(raw, params, fields)
        if expression and not returns:
            returns = _idents(raw, set(params) | set(fields) | {n for n, _ in locals_})[:4]
        methods.append(MethodInfo(name, params, raw.strip(), expression, locals_, returns, inputs))
    return methods


def _parse_file(path, text: str) -> list[ClassInfo]:
    masked = _mask(text)
    package = ""
    pm = re.search(r"^package\s+([\w.]+)", text, re.M)
    if pm:
        package = pm.group(1)
    rel = str(path).replace("\\", "/")
    marker = "/src/main/"
    if marker in rel:
        rel = rel.split(marker, 1)[1]
    classes = []
    for m in _DECL.finditer(masked):
        name = m.group(1)
        header_start = m.start()
        # 主构造参数
        paren = masked.find("(", m.end())
        brace = masked.find("{", m.end())
        fields: list[str] = []
        header = ""
        if paren >= 0 and (brace < 0 or paren < brace):
            pend = _match_paren(masked, paren)
            header = text[paren + 1:pend]
            fields = _params(header)
        if brace >= 0 and brace > header_start:
            bend = _match_brace(masked, brace)
            body = text[brace + 1:bend]
        else:
            body = ""
        # 类体里的成员 val（跳过函数内部：只看括号深度 0 的一行）
        methods = _parse_methods(body, fields)
        raw_kind = m.group(0)
        if raw_kind.startswith("data class") or raw_kind.startswith("data\n"):
            kind = "data class"
        elif "interface" in raw_kind:
            kind = "interface"
        elif raw_kind.startswith("object") or raw_kind.startswith("enum"):
            kind = raw_kind.split()[0]
        else:
            kind = "class"
        classes.append(ClassInfo(
            name=name,
            kind=kind,
            file=rel,
            package=package,
            fields=fields,
            methods=methods,
            header=" ".join(header.split()),
        ))
    return classes


@lru_cache(maxsize=1)
def load_index() -> dict[str, ClassInfo]:
    index: dict[str, ClassInfo] = {}
    for root in repo_source_roots():
        for path in root.rglob("*.kt"):
            text = path.read_text(encoding="utf-8")
            for cls in _parse_file(path, text):
                index[cls.name] = cls
    return index


def class_names() -> list[str]:
    return sorted(load_index())


def resolve_class(name: str) -> tuple[ClassInfo | None, list[str]]:
    index = load_index()
    raw = (name or "").strip()
    if not raw:
        return None, []
    if raw in index:
        return index[raw], []
    low = raw.lower()
    hits = [c for c in index if c.lower() == low]
    if len(hits) == 1:
        return index[hits[0]], []
    # 简单名后缀，例如 com.foo.BlackScholesPricer
    tail = raw.split(".")[-1]
    if tail in index and tail != raw:
        return index[tail], []
    scored = []
    for cand in index:
        if low in cand.lower() or cand.lower() in low:
            scored.append(cand)
    if not scored:
        scored = _close(raw, list(index))
    return None, scored[:8]


def _close(query: str, names: list[str]) -> list[str]:
    q = query.lower()

    def dist(a: str) -> int:
        b = a.lower()
        if abs(len(a) - len(q)) > 6:
            return 99
        prev = list(range(len(q) + 1))
        for ch in b:
            cur = [prev[0] + 1]
            for j, qc in enumerate(q, 1):
                cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ch != qc)))
            prev = cur
        return prev[-1]

    ranked = sorted(names, key=dist)
    return [n for n in ranked if dist(n) <= 4]


def flow_lines(cls: ClassInfo, method: str | None, variable: str | None, limit: int = 12) -> tuple[list[str], str]:
    methods = cls.methods
    if method:
        key = method.strip()
        methods = [m for m in cls.methods if m.name == key or m.name.lower() == key.lower()]
        if not methods:
            known = ", ".join(m.name for m in cls.methods) or "（这个类型没有方法体）"
            return [], f"class {cls.name} 里没有方法 {method}。已有方法：{known}"

    rows = []
    for m in methods:
        rows.append(f"方法 {m.name}({', '.join(m.params) or '无参数'})" + (" · 表达式体" if m.expression else ""))
        if m.params:
            rows.append("  参数：" + ", ".join(m.params))
        if not m.body and not m.expression:
            rows.append("  没有方法体（接口或抽象声明），过程内没有赋值数据流。")
            continue
        if m.inputs:
            rows.append("  读到的名字 / 路径：" + ", ".join(m.inputs[:16]))
        shown_locals = m.locals
        if variable:
            vpat = re.compile(rf"\b{re.escape(variable)}\b")
            shown_locals = [pair for pair in m.locals if pair[0] == variable or vpat.search(pair[1])]
            if not shown_locals and variable not in m.params and variable not in m.inputs and variable not in m.returns:
                rows.append(f"  变量 {variable} 不在这个方法的赋值、参数或返回里。")
                continue
        for name, rhs in shown_locals:
            downstream = []
            for other, other_rhs in m.locals:
                if re.search(rf"\b{name}\b", other_rhs) and other != name:
                    downstream.append(other)
            if any(re.search(rf"\b{name}\b", r) for r in m.returns) or name in m.returns:
                downstream.append("$return")
            rhs_show = rhs if len(rhs) <= 140 else rhs[:140] + "…"
            edge = f" → {', '.join(downstream)}" if downstream else ""
            rows.append(f"  变量 {name} = {rhs_show}{edge}")
        if m.returns:
            rows.append("  返回用到：" + ", ".join(m.returns))
        elif m.expression:
            rows.append("  返回：表达式体本身。")
        rows.append("")
    flat = [r for r in rows if r is not None]
    # 按方法块截断：行数
    kept, note = [], ""
    if len(flat) > limit * 4:
        kept = flat[: limit * 4]
        note = f"（仅显示前 {len(kept)} 行，原有 {len(flat)} 行。请加上 method 或 variable 缩小范围。）"
    else:
        kept = flat
    return kept, note
