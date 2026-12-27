"""管线：抓取 → 解析 → 时间窗 → 每源限流 → 去重 → 分类 → 渲染 → 落盘。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from . import config, curate, feeds, render

Fetcher = Callable[[dict, float], str]


def _default_fetcher(source: dict, timeout: float) -> str:
    return feeds.fetch_feed(source["url"], timeout=timeout)


def _err_text(e: Exception, max_chars: int = 200) -> str:
    return f"{type(e).__name__}: {e}"[:max_chars]


def _fetch_all(src_list: list[dict], fetcher: Fetcher, timeout: float, max_workers: int):
    """并发抓取；返回 ([(source, xml_text)], {source_id: error})。单个源失败不影响其它源。"""
    results: list[tuple[dict, str]] = []
    errors: dict[str, str] = {}

    if len(src_list) == 0:
        return results, errors

    if max_workers > 1 and len(src_list) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(src_list))) as pool:
            futures = {pool.submit(fetcher, src, timeout): src for src in src_list}
            for fut in as_completed(futures):
                src = futures[fut]
                try:
                    results.append((src, fut.result()))
                except Exception as e:  # noqa: BLE001 - 每个源单独兜底
                    errors[src["id"]] = _err_text(e)
    else:
        for src in src_list:
            try:
                results.append((src, fetcher(src, timeout)))
            except Exception as e:  # noqa: BLE001
                errors[src["id"]] = _err_text(e)
    return results, errors


def collect(
    sources_config: dict,
    now: datetime,
    *,
    window_hours: int | None = None,
    tz_name: str | None = None,
    limit_per_source: int | None = None,
    fetcher: Fetcher | None = None,
    max_workers: int = 6,
) -> dict:
    """采集一次，返回可直接交给 render_report 的数据结构（不写文件）。"""
    if now.tzinfo is None:
        raise ValueError("now 必须是带时区的时间")
    now = now.astimezone(timezone.utc)

    tz_name = tz_name or sources_config.get("timezone") or config.DEFAULT_TZ
    tz = config.get_tz(tz_name)
    window_hours = int(
        window_hours if window_hours is not None
        else sources_config.get("window_hours", config.DEFAULT_WINDOW_HOURS)
    )
    if window_hours <= 0:
        raise ValueError("window_hours 必须大于 0")
    limit = int(
        limit_per_source if limit_per_source is not None
        else sources_config.get("limit_per_source", config.DEFAULT_LIMIT_PER_SOURCE)
    )
    if limit < 0:
        raise ValueError("limit_per_source 不能为负数")
    timeout = float(sources_config.get("timeout", config.DEFAULT_TIMEOUT))
    src_list = sources_config.get("sources", [])
    fetcher = fetcher or _default_fetcher

    start = now - timedelta(hours=window_hours)

    fetched, errors = _fetch_all(src_list, fetcher, timeout, max_workers)

    valid_items: list[dict] = []
    invalid = 0
    for src, xml_text in fetched:
        try:
            items, skipped = feeds.parse_feed_with_stats(xml_text, src)
        except Exception as e:  # noqa: BLE001 - 单个源解析失败只记录
            errors[src["id"]] = f"解析失败：{_err_text(e)}"
            continue
        invalid += skipped
        valid_items.extend(items)

    in_window, window_stats = curate.filter_window(valid_items, start, now)

    overrides = {
        s["id"]: int(s["limit"])
        for s in src_list
        if s.get("limit") is not None
    }
    limited_items, limited = curate.limit_per_source(in_window, limit, overrides)
    unique_items, merged = curate.dedupe(limited_items)
    grouped = curate.group_by_category(unique_items)

    ok_sources = [s for s in src_list if s["id"] not in errors]
    failed_sources = [
        {"id": s["id"], "name": s["name"], "error": errors[s["id"]]}
        for s in src_list
        if s["id"] in errors
    ]
    stats = {
        "sources_total": len(src_list),
        "sources_ok": len(ok_sources),
        "invalid": invalid,
        "in_window": len(in_window),
        "merged": merged,
        "limited": limited,
        "unique": len(unique_items),
        **window_stats,
    }
    return {
        "generated_at": now,
        "start": start,
        "end": now,
        "window_hours": window_hours,
        "tz": tz,
        "tz_name": tz_name,
        "items": unique_items,
        "grouped": grouped,
        "failed_sources": failed_sources,
        "stats": stats,
    }


def report_filename(data: dict) -> str:
    date = data["generated_at"].astimezone(data["tz"]).strftime("%Y-%m-%d")
    return f"ai_news_{date}.md"


def write_report(data: dict, output_dir: str | Path | None = None) -> Path:
    """把渲染好的日报写到输出目录（默认 homework/outputs/），返回文件路径。"""
    out_dir = Path(output_dir) if output_dir else config.DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / report_filename(data)
    path.write_text(render.render_report(data), encoding="utf-8")
    return path


def run(
    *,
    now: datetime | None = None,
    sources_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    window_hours: int | None = None,
    tz_name: str | None = None,
    limit_per_source: int | None = None,
    fetcher: Fetcher | None = None,
    save: bool = True,
) -> dict:
    """完整跑一次：读配置 → collect → 渲染 → （默认）写日报文件。"""
    cfg = config.load_sources(sources_path)
    tz_name = tz_name or cfg.get("timezone") or config.DEFAULT_TZ
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=config.get_tz(tz_name))
    data = collect(
        cfg, now,
        window_hours=window_hours,
        tz_name=tz_name,
        limit_per_source=limit_per_source,
        fetcher=fetcher,
    )
    data["report"] = render.render_report(data)
    data["output_path"] = str(write_report(data, output_dir)) if save else None
    return data
