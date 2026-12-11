"""工具 joern_dataflow：一个 class 内部的变量数据流。没有 class 名就不跑。"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from common.paths import RISK_ENGINE, WEEK09
from tools import messages
from tools.kotlin_index import class_names, flow_lines, resolve_class

TOOL = "joern_dataflow"
_EXAMPLE = (
    '{"class_name":"BlackScholesPricer","method_name":"priceValue","variable":"spot"}'
)


def _joern_bin() -> str | None:
    home = os.environ.get("JOERN_HOME", "").strip()
    if home:
        for name in ("joern.bat", "joern", "joern-cli/joern.bat", "joern-cli/joern"):
            cand = Path(home) / name
            if cand.is_file():
                return str(cand)
    return shutil.which("joern") or shutil.which("joern.bat")


def _parse_bin() -> str | None:
    home = os.environ.get("JOERN_HOME", "").strip()
    if home:
        for name in ("joern-parse.bat", "joern-parse", "joern-cli/joern-parse.bat", "joern-cli/joern-parse"):
            cand = Path(home) / name
            if cand.is_file():
                return str(cand)
    return shutil.which("joern-parse") or shutil.which("joern-parse.bat")


def _run_joern(cls_file: Path, class_name: str, method_name: str) -> tuple[bool, str]:
    joern = _joern_bin()
    parse = _parse_bin()
    if not joern or not parse:
        return False, ""
    work = WEEK09 / "outputs" / "joern"
    work.mkdir(parents=True, exist_ok=True)
    cpg = work / "cpg.bin"
    script = WEEK09 / "tools" / "joern_query.sc"
    env = os.environ.copy()
    env["LINEAGE_CLASS"] = class_name
    env["LINEAGE_METHOD"] = method_name
    try:
        parsed = subprocess.run(
            [parse, str(cls_file), "--output", str(cpg)],
            capture_output=True, text=True, timeout=120, env=env,
        )
        if parsed.returncode != 0:
            err = (parsed.stderr or parsed.stdout or "").strip()
            return False, err[-800:]
        queried = subprocess.run(
            [joern, "--script", str(script), "--param", f"cpgFile={cpg}"],
            capture_output=True, text=True, timeout=120, env=env, cwd=str(work),
        )
    except subprocess.TimeoutExpired:
        raise
    except OSError as e:
        return False, str(e)
    text = ((queried.stdout or "") + "\n" + (queried.stderr or "")).strip()
    if queried.returncode != 0:
        return False, text[-800:]
    return True, text[-4000:]


def run(args: dict) -> dict:
    class_name = str(args.get("class_name") or "").strip()
    method_name = str(args.get("method_name") or "").strip()
    variable = str(args.get("variable") or "").strip()
    if not class_name:
        sample = "、".join(class_names()[:8])
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.param_block(
                TOOL, "class_name",
                "风险引擎里的一个 Kotlin class 简单名",
                class_name,
                _EXAMPLE + f"。可选 class 示例：{sample}",
            ),
        }
    if any(ch in class_name for ch in " \n\t/\\"):
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.param_block(
                TOOL, "class_name", "单个 class 简单名，不含空格和路径", class_name, _EXAMPLE,
            ),
        }

    cls, suggestions = resolve_class(class_name)
    if cls is None:
        hint = "、".join(suggestions) if suggestions else "、".join(class_names()[:8])
        return {
            "ok": False,
            "error_type": "empty",
            "content": messages.empty_block(
                "数据流",
                f"class {class_name}",
                [
                    "damianhoward/risk-engine 的 main 源码里没有这个类型",
                    "大小写或拼写不一致",
                    "它可能是信用风险概念（EAD/PD/LGD），这个仓库是权益期权的市场风险引擎，没有对应 class",
                ],
                [
                    f"改用这些已有 class 之一再调用：{hint}",
                    "一次只传一个 class_name，不要省略参数去扫整个仓库",
                ],
            ),
        }

    require = os.getenv("JOERN_REQUIRE", "").strip().lower() in {"1", "true", "yes"}
    joern = _joern_bin()
    src = _find_source(cls)
    if joern and src is not None:
        try:
            ok, text = _run_joern(src, cls.name, method_name)
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "error_type": "timeout",
                "content": messages.timeout_block(
                    "数据流", f"Joern 分析 {cls.name}", 120,
                    ["缩小到一个 method_name 再调用", "确认 JOERN_HOME 指向的前端能解析 Kotlin"],
                ),
            }
        if not ok:
            return {
                "ok": False,
                "error_type": "exec_error",
                "content": messages.fail_block(
                    "数据流",
                    f"Joern 已启动，但没有完成 {cls.name} 的 CPG 查询。",
                    text or "joern-parse / joern 返回非零，且没有可用的 CPG 输出。",
                    [
                        "确认本机 JDK 可用，并且 Joern 带 kotlin 前端",
                        f"只重试这一个 class：{_EXAMPLE}",
                        "不要改用别的 class 的结果充数",
                    ],
                ),
            }
        lines = [ln for ln in text.splitlines() if ln.strip()][:40]
        extra = ""
        if len(text.splitlines()) > 40:
            extra = f"（Joern 输出仅显示前 40 行，共 {len(text.splitlines())} 行。）"
        return {
            "ok": True,
            "error_type": None,
            "content": messages.ok_block(
                "数据流",
                f"{cls.name} 的变量数据流（引擎 joern）。",
                lines + ([extra] if extra else []),
                source="Joern CPG · damianhoward/risk-engine",
                scope=f"class {cls.name} · 文件 {cls.file}",
                as_of=messages.now_str(),
                note="这是 Joern 的赋值 / 局部变量列表，不是业务含义。业务等价要另调 semantic_embed 或 verify_dependency。",
            ),
        }

    if require:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "数据流",
                "JOERN_REQUIRE=1，但本机没有 joern 与 joern-parse。",
                "PATH 和 JOERN_HOME 都没有这两个命令，CPG 没有生成。",
                [
                    "安装 JDK 17+ 和 Joern，设置 JOERN_HOME 后用同一个 class_name 再调用",
                    "或去掉 JOERN_REQUIRE，允许返回标明 local-def-use 的过程内切片",
                ],
            ),
        }

    lines, note = flow_lines(cls, method_name or None, variable or None)
    if method_name and note and not lines:
        known = "、".join(m.name for m in cls.methods) or "无"
        return {
            "ok": False,
            "error_type": "empty",
            "content": messages.empty_block(
                "数据流",
                f"{cls.name}.{method_name}",
                ["方法名不在这个 class 里"],
                [f"改用已有方法：{known}", "method_name 可以省略，省略时列出这个 class 的每个方法"],
            ),
        }
    if variable and note == "" and not any(variable in ln for ln in lines):
        return {
            "ok": False,
            "error_type": "empty",
            "content": messages.empty_block(
                "数据流",
                f"变量 {variable}",
                [f"{cls.name} 的指定范围内没有这个赋值"],
                ["去掉 variable 看这个方法的全部局部变量", "或改 method_name"],
            ),
        }

    banner = [
        "引擎：local-def-use。Joern 没有执行。",
        "为什么：本机 PATH / JOERN_HOME 找不到 joern。下面是 Kotlin 赋值的过程内 def-use，不是 CPG，也不是 DDG。",
        "下一步：若必须要 Joern，安装后设置 JOERN_HOME，用同一个 class_name 再调用一次。",
        "回答时必须写 local-def-use，不要写成 Joern 的结论。",
    ]
    if cls.fields and not cls.methods:
        banner.append("字段（data class 主构造，没有方法体）：" + ", ".join(cls.fields))
    body = banner + lines
    if note:
        body.append(note)
    return {
        "ok": True,
        "error_type": None,
        "content": messages.ok_block(
            "数据流",
            f"{cls.name} 的过程内变量流向。",
            body,
            source="local-def-use · damianhoward/risk-engine " + cls.file,
            scope=f"仅 class {cls.name}" + (f" · 方法 {method_name}" if method_name else " · 该 class 的方法"),
            as_of=messages.now_str(),
            note="箭头右侧是后续引用了该变量的赋值或 $return。没有出现的名字不要补边。",
        ),
    }


def _find_source(cls) -> Path | None:
    for root in (RISK_ENGINE / "core" / "src" / "main", RISK_ENGINE / "app" / "src" / "main"):
        if not root.is_dir():
            continue
        for path in root.rglob("*.kt"):
            text = path.read_text(encoding="utf-8", errors="replace")
            if f"class {cls.name}" in text or f"object {cls.name}" in text or f"interface {cls.name}" in text:
                return path
    return None
