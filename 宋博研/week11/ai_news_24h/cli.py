"""命令行入口：python -m ai_news_24h [--now ...] [--window-hours N] ..."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from . import config, pipeline


def parse_now_arg(value: str | None, tz_name: str) -> datetime:
    """--now：ISO 时间（不带时区按日报时区解释）；只给日期时取当天 23:59:59。"""
    tz = config.get_tz(tz_name)
    if not value:
        return datetime.now(timezone.utc)
    s = value.strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        try:
            d = datetime.strptime(s, "%Y-%m-%d")
        except ValueError:
            raise ValueError(f"无法解析 --now：{value}") from None
        return d.replace(hour=23, minute=59, second=59, tzinfo=tz).astimezone(timezone.utc)
    iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        raise ValueError(
            f"无法解析 --now：{value}（示例：2026-12-21T21:00:00+08:00 或 2026-12-21）"
        ) from None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return dt.astimezone(timezone.utc)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m ai_news_24h",
        description="收集最近 24 小时 AI 圈新闻，去重分类后生成 Markdown 日报",
    )
    p.add_argument("--now", help="窗口终点（ISO 时间或 YYYY-MM-DD）；默认当前时间")
    p.add_argument("--window-hours", type=int, default=None, help="时间窗小时数，默认取 sources.json（24）")
    p.add_argument("--sources", default=None, help="新闻源配置 JSON，默认本技能目录下的 sources.json")
    p.add_argument("--output-dir", default=None, help="日报输出目录，默认本技能目录下的 outputs/")
    p.add_argument("--limit-per-source", type=int, default=None, help="每个源最多保留多少条，默认取 sources.json（20）")
    p.add_argument("--tz", default=None, help="日报时区，默认取 sources.json（Asia/Shanghai）")
    p.add_argument("--no-save", action="store_true", help="只打印摘要，不写日报文件")
    p.add_argument("--print", dest="print_md", action="store_true", help="把 Markdown 日报打印到标准输出")
    p.add_argument("--json", dest="as_json", action="store_true", help="把结构化结果打印到标准输出（含日报正文）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = config.load_sources(args.sources)
        tz_name = args.tz or cfg.get("timezone") or config.DEFAULT_TZ
        now = parse_now_arg(args.now, tz_name)
        data = pipeline.run(
            now=now,
            sources_path=args.sources,
            output_dir=args.output_dir,
            window_hours=args.window_hours,
            tz_name=tz_name,
            limit_per_source=args.limit_per_source,
            save=not args.no_save,
        )
    except (ValueError, OSError) as e:
        print(f"错误：{e}", file=sys.stderr)
        return 2

    if args.as_json:
        payload = {
            "generated_at": data["generated_at"].isoformat(),
            "window": {
                "start": data["start"].isoformat(),
                "end": data["end"].isoformat(),
                "tz": data["tz_name"],
            },
            "stats": data["stats"],
            "failed_sources": data["failed_sources"],
            "items": [
                {
                    "title": i["title"],
                    "url": i["url"],
                    "source": i["source"],
                    "published": i["published"].isoformat() if i.get("published") else None,
                    "category": i.get("category"),
                    "summary": i.get("summary", ""),
                    "also": i.get("also", []),
                }
                for i in data["items"]
            ],
            "output_path": data["output_path"],
            "report": data["report"],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        if args.print_md:
            print(data["report"])
        elif data["output_path"]:
            print(f"已生成：{data['output_path']}")
        s = data["stats"]
        print(
            "时间窗："
            f"{data['start'].astimezone(data['tz']).strftime('%Y-%m-%d %H:%M')} — "
            f"{data['end'].astimezone(data['tz']).strftime('%Y-%m-%d %H:%M')}"
            f"（{data['tz_name']}）"
        )
        print(
            f"采集：{s['sources_ok']}/{s['sources_total']} 个源成功，"
            f"窗口内 {s['in_window']} 条，去重后 {s['unique']} 条"
            + (f"，失败源 {len(data['failed_sources'])} 个" if data["failed_sources"] else "")
        )
        for f in data["failed_sources"]:
            print(f"  - 失败：{f['name']}：{f['error']}")

    return 0 if data["stats"]["sources_ok"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
