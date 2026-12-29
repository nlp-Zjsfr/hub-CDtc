#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 PPTX 构建成本地 RAG 索引。

流程：
  1. 逐页提取文字、表格、讲者备注；
  2. 用 PowerPoint 把每一页导出为 1600x900 PNG；
  3. 用多模态模型（默认 DeepSeek Flash）给整页图片生成简短“画面说明”；
  4. 一页一个 chunk，写出 data/index.json 与 data/slides/*.png。

用法（在项目根目录）：
    python rag/ingest.py --source "D:\\path\\week11_记忆与技能.pptx"
    python rag/ingest.py --no-vision
    python rag/ingest.py --force-render --workers 4
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag.config import (  # noqa: E402
    DATA_DIR,
    DEFAULT_BASE_URL,
    DEFAULT_EMBEDDING_META_PATH,
    DEFAULT_EMBEDDING_MODEL_PATH,
    DEFAULT_EMBEDDINGS_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_SLIDES_DIR,
    DEFAULT_SOURCE_PATH,
    DEFAULT_VISION_CACHE_PATH,
    DEFAULT_VISION_MODEL,
    env_or_registry,
    force_utf8,
)
from rag import vision  # noqa: E402
from rag.embedder import (  # noqa: E402
    build_corpus_embeddings,
    save_corpus_embeddings,
)

BRANDING_FRAGMENTS = ("八斗学院出品", "盗版必究", "八斗学院 · AI 课程")


def _is_branding(line: str) -> bool:
    line = line.strip()
    if not line:
        return False
    if any(fragment in line for fragment in BRANDING_FRAGMENTS):
        return True
    return "八斗学院" in line and ("出品" in line or "盗版" in line or "AI 课程" in line)


def _clean_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw in str(text or "").replace("\r", "\n").split("\n"):
        line = re.sub(r"[ \t\u3000]+", " ", raw).strip()
        if not line or _is_branding(line):
            continue
        lines.append(line)
    return lines


def _table_to_markdown(table) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            value = " ".join(str(cell.text or "").split())
            cells.append(value.replace("|", "\\|"))
        rows.append(cells)
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    header = "| " + " | ".join(rows[0]) + " |"
    separator = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n".join([header, separator, *body])


def _extract_slide(slide, slide_number: int) -> dict[str, Any]:
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    blocks: list[str] = []
    tables: list[str] = []
    has_picture = False
    has_chart = False

    def walk(shapes) -> None:
        nonlocal has_picture, has_chart
        for shape in shapes:
            try:
                if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                    walk(shape.shapes)
            except Exception:
                pass
            try:
                if shape.has_table and shape.has_table:
                    markdown = _table_to_markdown(shape.table)
                    if markdown:
                        tables.append(markdown)
            except Exception:
                pass
            try:
                if shape.has_chart and shape.has_chart:
                    has_chart = True
            except Exception:
                pass
            try:
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    has_picture = True
            except Exception:
                pass
            try:
                if shape.has_text_frame:
                    cleaned = _clean_lines(shape.text_frame.text)
                    if cleaned:
                        blocks.append("\n".join(cleaned))
            except Exception:
                pass

    walk(slide.shapes)

    # 去掉完全重复的文本块（页眉/页脚偶尔重复出现）。
    unique_blocks: list[str] = []
    seen_blocks: set[str] = set()
    for block in blocks:
        key = re.sub(r"\s+", "", block)
        if key and key not in seen_blocks:
            unique_blocks.append(block)
            seen_blocks.add(key)

    section = ""
    title = ""
    start = 0
    if unique_blocks:
        first = unique_blocks[0].strip()
        if re.fullmatch(r"\d{2}", first) or re.match(r"^\d{2}\s*[·.]\s*\S", first):
            section = first
            start = 1
    if start < len(unique_blocks):
        title = unique_blocks[start].strip()
        start += 1
    elif unique_blocks:
        title = unique_blocks[0].strip()
        start = 1
    if section and title and re.fullmatch(r"\d{2}", section):
        # 章节过渡页：把章节号与小标题合成完整章节名。
        section = f"{section} · {title}"
    if not section:
        section = "课程导入" if slide_number == 1 else "课程内容"
    if not title:
        title = f"第 {slide_number} 页"

    heading_keys = {re.sub(r"\s+", "", title), re.sub(r"\s+", "", section)}
    body_lines: list[str] = []
    seen_lines: set[str] = set()
    for block in unique_blocks[start:]:
        for line in block.split("\n"):
            key = re.sub(r"\s+", "", line)
            if not key or key in heading_keys or key in seen_lines:
                continue
            body_lines.append(line)
            seen_lines.add(key)

    notes = ""
    try:
        if slide.has_notes_slide:
            notes = "\n".join(_clean_lines(slide.notes_slide.notes_text_frame.text))
    except Exception:
        notes = ""

    parts: list[str] = []
    if body_lines:
        parts.append("\n".join(body_lines))
    if tables:
        parts.append("【表格】\n" + "\n\n".join(tables))
    if notes:
        parts.append("【讲者备注】\n" + notes)

    return {
        "slide": slide_number,
        "title": title,
        "section": section,
        "text": "\n".join(body_lines),
        "tables": tables,
        "notes": notes,
        "pre_body": "\n\n".join(parts),
        "has_table": bool(tables),
        "has_picture": has_picture,
        "has_chart": has_chart,
        "has_visual": bool(has_picture or has_chart),
    }


def extract_deck(source: Path) -> list[dict[str, Any]]:
    from pptx import Presentation

    presentation = Presentation(str(source))
    slides: list[dict[str, Any]] = []
    for index, slide in enumerate(presentation.slides, start=1):
        slides.append(_extract_slide(slide, index))
    return slides


# ── 页面渲染 ───────────────────────────────────────────────────────────────
def render_slides(
    source: Path,
    output_dir: Path,
    *,
    force: bool = False,
    width: int = 1600,
    height: int = 900,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    print("正在用 PowerPoint 导出逐页图片…")
    try:
        import pythoncom
        import win32com.client
    except ImportError as exc:
        raise RuntimeError(
            "缺少 pywin32，无法渲染 PPT 图片。可安装 pywin32，或使用已有 data/slides。"
        ) from exc

    pythoncom.CoInitialize()
    app = None
    presentation = None
    exported: list[Path] = []
    try:
        app = win32com.client.DispatchEx("PowerPoint.Application")
        presentation = app.Presentations.Open(
            str(source),
            ReadOnly=True,
            Untitled=False,
            WithWindow=False,
        )
        for index in range(1, presentation.Slides.Count + 1):
            target = output_dir / f"slide-{index:02d}.png"
            if not force and target.exists():
                exported.append(target)
                continue
            presentation.Slides(index).Export(str(target), "PNG", width, height)
            exported.append(target)
            print(f"  已导出 {target.name}")
    finally:
        try:
            if presentation is not None:
                presentation.Close()
        except Exception:
            pass
        try:
            if app is not None:
                app.Quit()
        except Exception:
            pass
        try:
            pythoncom.CoUninitialize()
        except Exception:
            pass
    return exported


def ensure_slides(
    source: Path,
    output_dir: Path,
    slide_count: int,
    *,
    force: bool = False,
    no_render: bool = False,
) -> tuple[list[Path], str]:
    expected = [output_dir / f"slide-{index:02d}.png" for index in range(1, slide_count + 1)]
    missing = [path for path in expected if not path.exists()]
    if no_render:
        if missing:
            print(f"跳过渲染：缺少 {len(missing)} 张页面图片，将只索引文字。")
        return expected, "复用已有图片"
    if not missing and not force:
        print(f"复用已有 {len(expected)} 张页面图片。")
        return expected, "复用已有图片"
    try:
        render_slides(source, output_dir, force=force)
        return expected, "PowerPoint 导出"
    except Exception as exc:
        if not missing:
            print(f"渲染失败，继续使用已有图片：{type(exc).__name__}: {exc}")
            return expected, "渲染失败，复用已有图片"
        print(f"渲染失败，图片将不可用：{type(exc).__name__}: {exc}")
        return expected, f"渲染失败：{type(exc).__name__}"


# ── 画面说明缓存 ───────────────────────────────────────────────────────────
def _load_vision_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "items": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("items"), dict):
            return payload
    except Exception:
        pass
    return {"version": 1, "items": {}}


def _cache_caption(cache: dict[str, Any], key: str) -> str:
    value = (cache.get("items") or {}).get(key)
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("caption") or "")
    return ""


def _save_vision_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    tmp.replace(path)


def build_index(
    source: Path,
    *,
    index_path: Path,
    slides_dir: Path,
    cache_path: Path,
    use_vision: bool = True,
    force_render: bool = False,
    no_render: bool = False,
    workers: int = 4,
    caption_model: str = "",
    original_source: str | None = None,
    use_embedding: bool = True,
    embedding_model: str | Path | None = None,
    embedding_device: str | None = None,
    embedding_batch_size: int = 4,
    embeddings_path: str | Path | None = None,
    embedding_meta_path: str | Path | None = None,
) -> dict[str, Any]:
    started = time.time()
    slides = extract_deck(source)
    slide_count = len(slides)
    if not slide_count:
        raise RuntimeError("PPTX 中没有幻灯片。")

    images, render_mode = ensure_slides(
        source,
        slides_dir,
        slide_count,
        force=force_render,
        no_render=no_render,
    )

    caption_model = (
        caption_model
        or env_or_registry("DEEPSEEK_MODEL_FLASH")
        or DEFAULT_VISION_MODEL
    )
    api_key = env_or_registry("DEEPSEEK_API_KEY")
    base_url = env_or_registry("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL
    cache = _load_vision_cache(cache_path)
    cache_lock = threading.Lock()
    captions: dict[int, str] = {}
    jobs: list[tuple[int, Path, str, dict[str, Any]]] = []

    for slide, image in zip(slides, images):
        caption = ""
        if image.exists():
            context = "\n".join([
                str(slide.get("title") or ""),
                str(slide.get("section") or ""),
                str(slide.get("pre_body") or ""),
            ])
            key = vision.cache_key(image, caption_model, context)
            caption = _cache_caption(cache, key)
            if caption:
                captions[slide["slide"]] = caption
            elif use_vision:
                jobs.append((slide["slide"], image, key, slide))
        else:
            print(f"第 {slide['slide']} 页图片不存在，跳过画面说明。")

    if use_vision and jobs:
        if not api_key:
            print("未检测到 DEEPSEEK_API_KEY：跳过缺失的画面说明。")
        else:
            print(f"正在用 {caption_model} 生成 {len(jobs)} 页画面说明（workers={workers}）…")

            def run_job(job):
                number, image, key, slide = job
                caption = vision.caption_slide(
                    image,
                    number,
                    str(slide.get("title") or ""),
                    str(slide.get("section") or ""),
                    str(slide.get("pre_body") or ""),
                    api_key=api_key,
                    base_url=base_url,
                    model=caption_model,
                    max_tokens=450,
                )
                return number, key, caption

            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futures = [pool.submit(run_job, job) for job in jobs]
                for future in as_completed(futures):
                    try:
                        number, key, caption = future.result()
                    except Exception as exc:
                        print(f"  画面说明失败：{type(exc).__name__}: {exc}")
                        continue
                    captions[number] = caption
                    with cache_lock:
                        cache.setdefault("items", {})[key] = {
                            "caption": caption,
                            "updated_at": datetime.now().isoformat(timespec="seconds"),
                        }
                        _save_vision_cache(cache_path, cache)
                    print(f"  第 {number} 页：{caption[:94]}{'…' if len(caption) > 94 else ''}")

    chunks: list[dict[str, Any]] = []
    caption_count = 0
    for slide, image in zip(slides, images):
        caption = captions.get(slide["slide"], "")
        if caption:
            caption_count += 1
        body_parts = []
        if slide["pre_body"]:
            body_parts.append(slide["pre_body"])
        if caption:
            body_parts.append("【画面补充】\n" + caption)
        body = "\n\n".join(body_parts).strip()
        content = (
            f"第 {slide['slide']} 页 · {slide['section']}\n"
            f"标题：{slide['title']}"
            + (f"\n\n{body}" if body else "")
        )
        image_file = image.name if image.exists() else ""
        chunks.append({
            "id": f"slide-{slide['slide']:02d}",
            "slide": slide["slide"],
            "title": slide["title"],
            "section": slide["section"],
            "body": body,
            "content": content,
            "image_caption": caption,
            "notes": slide["notes"],
            "tables": slide["tables"],
            "image_file": image_file,
            "has_table": slide["has_table"],
            "has_picture": slide["has_picture"],
            "has_chart": slide["has_chart"],
            "has_visual": slide["has_visual"],
            "content_chars": len(content),
        })

    biencoder_meta: dict[str, Any] = {}
    embeddings: Any = None
    if use_embedding:
        print("正在生成 BiEncoder 文档向量（Qwen3-Embedding-0.6B）…")
        embeddings, full_embedding_meta = build_corpus_embeddings(
            chunks,
            model_path=embedding_model or None,
            device=embedding_device or None,
            batch_size=embedding_batch_size,
        )
        embeddings_path = Path(embeddings_path or DEFAULT_EMBEDDINGS_PATH)
        embedding_meta_path = Path(embedding_meta_path or DEFAULT_EMBEDDING_META_PATH)
        save_corpus_embeddings(
            embeddings,
            full_embedding_meta,
            embeddings_path=embeddings_path,
            meta_path=embedding_meta_path,
        )
        biencoder_meta = {
            key: full_embedding_meta[key]
            for key in (
                "model_name",
                "model_path",
                "dimension",
                "doc_count",
                "corpus_sha256",
                "normalized",
                "device",
                "max_length",
                "generated_at",
            )
        }
        print(
            f"  向量完成：{len(chunks)} 条文档，dim={full_embedding_meta['dimension']}，"
            f"用时 {full_embedding_meta['elapsed_s']}s，保存至 {embeddings_path}"
        )

    deck_title = slides[0].get("title") or source.stem
    image_count = sum(1 for image in images if image.exists())
    meta = {
        "title": deck_title,
        "source_file": source.name,
        "original_source": original_source or str(source),
        "slide_count": slide_count,
        "chunk_count": len(chunks),
        "indexed_at": datetime.now().isoformat(timespec="seconds"),
        "caption_count": caption_count,
        "image_count": image_count,
        "vision_enabled": caption_count > 0,
        "vision_model": caption_model if caption_count else "",
        "render_mode": render_mode,
        "retrieval": "bm25+biencoder" if use_embedding else "bm25",
        "recall_per_route": 10,
        "fusion": "rrf_k60",
        "tokenizer": "zh-char-1/2/3-gram + en-word; title boost 3; BM25",
        "biencoder": biencoder_meta,
        "caption_coverage": round(caption_count / slide_count, 3) if slide_count else 0,
    }
    payload = {"meta": meta, "chunks": chunks}
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = index_path.with_suffix(index_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(index_path)

    elapsed = time.time() - started
    print(
        f"索引完成：{slide_count} 页，{image_count} 张图片，"
        f"{caption_count} 条画面说明，{len(chunks)} 个 chunks，用时 {elapsed:.1f}s"
    )
    print(f"  index  : {index_path}")
    print(f"  slides : {slides_dir}")
    print(f"  cache  : {cache_path}")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="构建《记忆与技能》课件 RAG 索引",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE_PATH), help="源 PPTX 路径")
    parser.add_argument("--index", default=str(DEFAULT_INDEX_PATH), help="输出 index.json")
    parser.add_argument("--slides-dir", default=str(DEFAULT_SLIDES_DIR), help="逐页图片目录")
    parser.add_argument("--cache", default=str(DEFAULT_VISION_CACHE_PATH), help="画面说明缓存")
    parser.add_argument("--no-vision", action="store_true", help="不调用多模态模型")
    parser.add_argument("--force-render", action="store_true", help="强制重新导出所有页面图片")
    parser.add_argument("--no-render", action="store_true", help="不调用 PowerPoint，复用已有图片")
    parser.add_argument("--workers", type=int, default=4, help="画面说明并发数")
    parser.add_argument("--vision-model", default="", help="画面说明模型，默认 DeepSeek Flash")
    parser.add_argument("--no-copy-source", action="store_true", help="不把源文件复制到 data/deck.pptx")
    parser.add_argument("--no-embedding", action="store_true", help="不生成 BiEncoder 文档向量")
    parser.add_argument(
        "--embedding-model",
        default="",
        help=(
            "本地 embedding 模型目录；默认 "
            f"{DEFAULT_EMBEDDING_MODEL_PATH}（可用 EMBEDDING_MODEL_PATH 覆盖）"
        ),
    )
    parser.add_argument("--embedding-device", default="", help="cuda / cpu，默认自动")
    parser.add_argument("--embedding-batch-size", type=int, default=4)
    parser.add_argument("--embeddings", default=str(DEFAULT_EMBEDDINGS_PATH), help="embeddings.npy 输出路径")
    parser.add_argument(
        "--embedding-meta",
        default=str(DEFAULT_EMBEDDING_META_PATH),
        help="embedding_meta.json 输出路径",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    force_utf8()
    args = parse_args(argv)
    source = Path(args.source).expanduser().resolve()
    if not source.exists():
        print(f"找不到源 PPTX：{source}")
        return 1

    original_source = str(source)
    target_source = DEFAULT_SOURCE_PATH
    if source != target_source and not args.no_copy_source:
        target_source.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target_source)
        print(f"已复制源文件 → {target_source}")
        source = target_source

    try:
        build_index(
            source,
            index_path=Path(args.index),
            slides_dir=Path(args.slides_dir),
            cache_path=Path(args.cache),
            use_vision=not args.no_vision,
            force_render=args.force_render,
            no_render=args.no_render,
            workers=args.workers,
            caption_model=args.vision_model,
            original_source=original_source,
            use_embedding=not args.no_embedding,
            embedding_model=args.embedding_model,
            embedding_device=args.embedding_device or None,
            embedding_batch_size=args.embedding_batch_size,
            embeddings_path=args.embeddings,
            embedding_meta_path=args.embedding_meta,
        )
    except Exception as exc:
        print(f"构建失败：{type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
