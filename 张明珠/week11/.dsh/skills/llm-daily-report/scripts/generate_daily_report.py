#!/usr/bin/env python3
"""
生成「大模型行业日报」的命令行脚本（项目级 skill 复用入口）。

复用当前项目已有的能力：
  - tools.websearch.web_search  → DeepSeek Search API
  - common.llm_client.chat      → LLM（默认 DeepSeek，兼容任意 OpenAI 接口）
  - tools.registry              → web_search 工具 schema 的唯一来源

用法（在项目根目录执行）：
  python .dsh/skills/llm-daily-report/scripts/generate_daily_report.py
  python .dsh/skills/llm-daily-report/scripts/generate_daily_report.py \\
      --date 2026-12-24 --out outputs/daily_reports/2026-12-24_大模型日报.md

环境变量（与项目其余入口一致）：
  LLM_API_KEY / DEEPSEEK_API_KEY   必填
  LLM_BASE_URL                     默认 https://api.deepseek.com
  LLM_MODEL                        默认 deepseek-v4-flash
  LLM_DISABLE_THINKING             设为 1 时关闭思考模式
  DEEPSEEK_SEARCH_BASE_URL         可选，搜索接口地址
  DEEPSEEK_SEARCH_TIMEOUT          可选，搜索超时（秒）

依赖：Python 3.10+，pip install -r requirements.txt。
注意：脚本只生成和控制台输出；提交前请人工抽查日期、关键数字与链接。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

BEIJING = timezone(timedelta(hours=8))
DEFAULT_MAX_SEARCHES = 10
MAX_SEARCHES_LIMIT = 50
MAX_TOOL_CHARS = 16000
MIN_SEARCHES_BEFORE_WRITE = 3

SYSTEM_PROMPT = """你是一名大模型行业新闻编辑，为开发者与行业从业者撰写每日简报。

你的工作原则：
1. 必须使用 web_search 工具检索当天真实网页，绝不凭记忆编造新闻、数字、日期、引语、标题或链接。
2. 只把可信来源写入日报：优先官方原文（官网、官方博客、公告、changelog、GitHub、Hugging Face、官方公众号），其次是权威媒体/通讯社，再其次是专业媒体与研究机构。
3. 同一条消息至少核对主体、日期、关键数字和原始链接。区分“厂商官方数据/媒体转述/第三方评测/编辑判断”。
4. 检索失败、结果为空或无法覆盖目标日期时，如实写明“检索受限/未找到可靠来源”，不要用记忆补写新闻。
5. 只输出最终的日报 Markdown 正文，不要输出检索过程、前言、解释或代码围栏。
6. 日报是信息整理，不给出投资建议，不预测股价或市场涨跌。"""

REPORT_RULES = """任务：生成指定目标日期的大模型行业日报（中文）。

日期与时间窗口
- 以目标日期（北京时间）当天发布的新闻为主。
- 海外时区消息若原始发布日期早 1–2 天、但在目标日期被集中报道，可以收录，但要在条目中标注“原发 M月D日”。
- 不要把旧闻当今日新闻；日期不确定的消息不收录。

检索要求
- 最多允许 {max_searches} 次 web_search 调用。先做 5–8 组不同角度的查询，再按需补充。
- 必查角度：模型发布/开源/升级；产品与商业化（Agent、API、定价、用户或 Token 用量）；安全治理/监管/研究；算力/融资/合作/政策；国内外主要厂商动态。
- 中英文都要搜；同一事件用多个来源交叉验证。
- 在 query 中写明目标日期；若搜索工具支持日期语法，使用 after:YYYY-MM-DD / before:YYYY-MM-DD 缩小到目标日期前后 1–2 天。
- 搜索默认 top_k=5、need_content=false 省上下文；对关键条目再用 top_k=3、need_content=true（如工具支持）核验正文。
- 已有的 5–6 组检索足以覆盖多数日期，不要为了用满预算而重复搜索；同一 query 不要原样重试。

筛选与写作要求
- 全篇通常选 8–12 条，按重要性排序；当天没有重大新闻时可以少写，但要明确说明，不要凑数。
- 同一事件合并为一条；剔除传闻、无来源截图、纯观点和重复旧闻。
- 今日看点 3–5 条；各新闻板块无重要更新时写“今日无重要更新”。
- 每条新闻 2–4 句：发生了什么 + 关键数字/事实 + 影响或看点；附直接来源的 Markdown 链接，并在需要时注明原发日期。
- 关键数字要能在原文或权威报道中找到；注明是官方口径还是媒体转述。
- 趋势判断 3–4 条，明确标注“编辑判断”，不做投资建议或股价预测。
- 只输出日报 Markdown 正文，严格按照报告模板的结构和标题，不要加代码围栏。"""


# ---------------------------------------------------------------------------
# 路径与参数
# ---------------------------------------------------------------------------

def find_project_root() -> Path:
    """向上查找同时包含 tools/websearch.py 与 common/llm_client.py 的项目根。"""
    script = Path(__file__).resolve()
    for parent in script.parents:
        if (parent / "tools" / "websearch.py").is_file() and (parent / "common" / "llm_client.py").is_file():
            return parent
    raise RuntimeError(
        "找不到项目根目录（需包含 tools/websearch.py 与 common/llm_client.py）。"
        "请在项目根目录执行本脚本，或把脚本放回项目的 .dsh/skills/llm-daily-report/scripts/ 下。"
    )


def setup_console() -> None:
    """Windows 控制台默认编码可能不是 UTF-8，避免打印中文/报告时报错。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="生成指定日期的大模型行业日报（复用当前项目的 web_search 与 LLM）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--date", help="目标日期 YYYY-MM-DD（北京时间）；省略则取今天")
    parser.add_argument(
        "--out",
        help="输出 Markdown 路径；省略则写入 <项目根>/outputs/daily_reports/YYYY-MM-DD_大模型日报.md",
    )
    parser.add_argument(
        "--max-searches",
        type=int,
        default=DEFAULT_MAX_SEARCHES,
        help=f"web_search 调用次数上限（1–{MAX_SEARCHES_LIMIT}）",
    )
    parser.add_argument("--force", action="store_true", help="输出文件已存在时覆盖")
    parser.add_argument("--print", dest="print_report", action="store_true", help="把完整日报打印到 stdout")
    parser.add_argument("--quiet", action="store_true", help="隐藏检索进度日志（仍然输出统计和结果路径）")
    args = parser.parse_args(argv)
    if not 1 <= args.max_searches <= MAX_SEARCHES_LIMIT:
        parser.error(f"--max-searches 需在 1–{MAX_SEARCHES_LIMIT} 之间")
    return args


def resolve_target_date(value: Optional[str]) -> date:
    now = datetime.now(BEIJING)
    if not value:
        return now.date()
    try:
        target = datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError("--date 必须是 YYYY-MM-DD 格式，例如 2026-12-24") from exc
    if target > now.date():
        raise ValueError(f"--date 不能晚于今天（北京时间 {now.date().isoformat()}）")
    return target


def resolve_output_path(project_root: Path, value: Optional[str], target: date) -> Path:
    if value:
        out = Path(value).expanduser()
        if not out.is_absolute():
            out = Path.cwd() / out
        return out
    return project_root / "outputs" / "daily_reports" / f"{target.isoformat()}_大模型日报.md"


# ---------------------------------------------------------------------------
# 项目模块加载
# ---------------------------------------------------------------------------

def load_project_modules(project_root: Path):
    """延迟加载项目模块，保证 --help 不依赖 openai 等第三方包。"""
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    try:
        from common import llm_client
        from tools import registry
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"缺少 Python 依赖模块「{exc.name}」。请在项目根目录执行："
            "pip install -r requirements.txt"
        ) from exc
    return llm_client, registry


def load_template(script_path: Path) -> str:
    template_path = script_path.resolve().parent.parent / "references" / "report-template.md"
    try:
        return template_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"读取日报模板失败：{template_path}（{exc}）") from exc


# ---------------------------------------------------------------------------
# 生成流程
# ---------------------------------------------------------------------------

def build_messages(target: date, max_searches: int, template: str) -> list[dict]:
    today = datetime.now(BEIJING).date()
    date_cn = f"{target.year}年{target.month}月{target.day}日"
    weekday = "一二三四五六日"[target.weekday()]
    template = template.replace("{{日期}}", date_cn)

    system = SYSTEM_PROMPT + "\n\n" + REPORT_RULES.replace("{max_searches}", str(max_searches))
    user = (
        f"请生成 {date_cn}（星期{weekday}，北京时间）的大模型行业日报。\n"
        f"- 目标日期：{target.isoformat()}（北京时间）\n"
        f"- 生成日期：{today.isoformat()}\n"
        "- 日期检索窗口建议：目标日期前 1 天到目标日期后 1 天（若工具支持 after:/before: 语法）。\n"
        "- 可用工具：web_search（最多 "
        f"{max_searches} 次调用）。\n\n"
        "请严格按以下报告模板输出 Markdown 正文（只输出正文）：\n\n"
        f"{template}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _assistant_message(msg, tool_calls) -> dict:
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
            }
            for tc in tool_calls
        ],
    }


def _truncate(text: str, limit: int = MAX_TOOL_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n...（工具输出过长，已截断；原长 {len(text)} 字符）"


def _sanitize_report(text: str) -> str:
    """去掉模型偶尔加上的整段代码围栏，并补一个末尾换行。"""
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text + ("\n" if text else "")


def generate_report(
    llm_client,
    registry,
    target: date,
    max_searches: int,
    template: str,
    log,
) -> tuple[str, int, dict]:
    """运行一个只暴露 web_search 的小型工具循环，返回 (日报, 检索次数, token 用量)。"""
    web_tools = [
        spec for spec in registry.get_python_schema()
        if spec.get("function", {}).get("name") == "web_search"
    ]
    if not web_tools:
        raise RuntimeError("tools/registry.py 中没有 web_search schema，无法生成日报。")

    messages = build_messages(target, max_searches, template)
    searches = 0
    rounds = 0
    max_rounds = max_searches * 2 + 5
    total_prompt = 0
    total_completion = 0
    use_tools = True
    report = ""
    final_requested = False
    search_reminded = False
    min_searches = min(MIN_SEARCHES_BEFORE_WRITE, max_searches)

    while True:
        rounds += 1
        if rounds > max_rounds:
            raise RuntimeError("模型交互次数超过安全上限，生成中止。")

        tools = web_tools if use_tools else None
        msg, usage = llm_client.chat(messages, tools=tools)
        total_prompt += int(usage.get("prompt", 0))
        total_completion += int(usage.get("completion", 0))

        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            report = (msg.content or "").strip()
            if searches < min_searches:
                if not search_reminded:
                    search_reminded = True
                    if report:
                        messages.append({"role": "assistant", "content": report})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"目前只完成了 {searches} 次 web_search，未达到最低核验要求"
                            f"（至少 {min_searches} 次）。请先调用 web_search 从不同角度检索目标日期，"
                            "再输出日报；不要凭记忆写新闻。"
                        ),
                    })
                    continue
                if searches == 0:
                    raise RuntimeError(
                        "模型没有进行任何网页检索就尝试生成日报；为避免编造新闻，生成中止。"
                    )
            if report:
                break
            if use_tools and not final_requested:
                final_requested = True
                use_tools = False
                messages.append({
                    "role": "user",
                    "content": "请直接输出完整的日报 Markdown 正文，不要调用工具，也不要返回空内容。",
                })
                continue
            raise RuntimeError("模型没有返回日报正文。")

        if not use_tools:
            # 理论上工具栏已关闭，模型不应再请求工具；若网关仍返回，直接收尾避免死循环。
            raise RuntimeError("已关闭工具调用后模型仍请求工具，生成中止。")

        messages.append(_assistant_message(msg, tool_calls))

        for tc in tool_calls:
            if searches >= max_searches:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": "检索次数已达上限，本次工具调用未执行。请基于已有结果完成日报。",
                })
                continue

            searches += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("参数必须是 JSON 对象")
                parse_err = ""
            except Exception as exc:
                args = {}
                parse_err = f"参数不是合法 JSON 对象：{exc}"

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            elif name != "web_search":
                res = {
                    "ok": False,
                    "content": f"只允许调用 web_search，收到未知工具：{name}",
                    "error_type": "exec_error",
                    "latency_ms": 0,
                }
            else:
                query_preview = str(args.get("query", "")).replace("\n", " ")[:100]
                log(f"[检索 {searches}/{max_searches}] {query_preview}")
                res = registry.dispatch("web_search", args)
                log(
                    f"    -> ok={res.get('ok')} error_type={res.get('error_type')} "
                    f"latency={res.get('latency_ms', 0)}ms"
                )

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": _truncate(str(res.get("content", ""))),
            })

        if searches >= max_searches:
            use_tools = False
            messages.append({
                "role": "user",
                "content": (
                    "（系统提示）web_search 调用次数已用完。请立即基于已经获取的检索结果，"
                    "严格按报告模板输出完整的日报 Markdown；不要再请求调用工具。"
                    "没查到的内容不要编造，可如实写“检索受限/未找到可靠来源”。"
                ),
            })

    report = _sanitize_report(report)
    if not report:
        raise RuntimeError("模型返回的日报正文为空。")
    usage = {"prompt": total_prompt, "completion": total_completion}
    return report, searches, usage


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    setup_console()
    args = parse_args(argv)

    try:
        target = resolve_target_date(args.date)
        project_root = find_project_root()
        out_path = resolve_output_path(project_root, args.out, target)

        if out_path.exists() and out_path.is_dir():
            raise RuntimeError(f"输出路径是一个目录：{out_path}")
        if out_path.exists() and not args.force:
            raise RuntimeError(
                f"输出文件已存在：{out_path}\n"
                "为避免覆盖已有日报，请加 --force 覆盖，或用 --out 指定其他路径。"
            )

        llm_client, registry = load_project_modules(project_root)
        try:
            llm_client.get_client()
        except Exception as exc:
            raise RuntimeError(
                f"LLM 配置无效：{exc}\n"
                "请配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）；"
                "搜索 API 也复用该 Key。"
            ) from exc

        template = load_template(Path(__file__))
        log = (lambda _msg: None) if args.quiet else (lambda msg: print(msg, file=sys.stderr, flush=True))

        today = datetime.now(BEIJING).date()
        if (today - target).days > 30:
            log(f"[提示] 目标日期距今天超过 30 天，实时搜索可能无法覆盖该日期，请抽检结果日期。")
        log(f"目标日期：{target.isoformat()}（北京时间）；最多检索 {args.max_searches} 次。")

        report, searches, usage = generate_report(
            llm_client, registry, target, args.max_searches, template, log
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and not args.force:
            raise RuntimeError(f"生成期间输出文件已出现：{out_path}；为避免覆盖，未保存。请用 --out 换一个路径。")
        out_path.write_text(report, encoding="utf-8")

        summary = (
            f"已保存：{out_path}（web_search {searches} 次；"
            f"tokens: prompt={usage['prompt']}, completion={usage['completion']}）"
        )
        print(summary, file=sys.stderr)
        if args.print_report:
            print(report, end="")
        else:
            print(str(out_path))
        return 0
    except KeyboardInterrupt:
        print("已取消。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"生成失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
