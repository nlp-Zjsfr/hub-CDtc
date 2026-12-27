#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generic PPTX RAG helper used by the `pptx-rag` DSH skill.

Build a local BM25 + BiEncoder index for any .pptx and query it.
No server, no permanent process, and no LLM call for normal retrieval.

Examples (PowerShell):
    python pptx_rag.py build --pptx "D:\\path\\deck.pptx"
    python pptx_rag.py build --pptx "D:\\path\\deck.pptx" --no-vision
    python pptx_rag.py search --workspace "<workspace>" --query "问题" --top-k 10
    python pptx_rag.py info --workspace "<workspace>"
    python pptx_rag.py slide --workspace "<workspace>" --slide 3
    python pptx_rag.py outline --workspace "<workspace>"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

# Do not leave __pycache__ inside the installed skill directory.
sys.dont_write_bytecode = True

from rag.config import env_or_registry, force_utf8  # noqa: E402
from rag.embedder import default_model_path  # noqa: E402
from rag.ingest import build_index  # noqa: E402
from tools.knowledge_base import get_meta, search_knowledge  # noqa: E402

MANIFEST_NAME = "manifest.json"
INDEX_REL = Path("data") / "index.json"
EMBEDDINGS_REL = Path("data") / "embeddings.npy"
EMBEDDING_META_REL = Path("data") / "embedding_meta.json"
SLIDES_REL = Path("data") / "slides"
VISION_CACHE_REL = Path("data") / "vision_cache.json"
SOURCE_COPY_REL = Path("source.pptx")


def _json_dump(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _workspace_root() -> Path:
    override = env_or_registry("PPTX_RAG_HOME")
    return Path(override).expanduser().resolve() if override else (Path.cwd() / ".pptx-rag")


def _slug(source: Path) -> str:
    stem = re.sub(r'[\\/:*?"<>|\s]+', "_", source.stem).strip("._")
    if not stem:
        stem = "deck"
    digest = hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{stem[:48]}-{digest}"


def _new_workspace(source: Path, out: str | None) -> Path:
    if out:
        return Path(out).expanduser().resolve()
    return (_workspace_root() / _slug(source)).resolve()


def _manifest_path(workspace: Path) -> Path:
    return workspace / MANIFEST_NAME


def _read_manifest(workspace: Path) -> dict[str, Any]:
    path = _manifest_path(workspace)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _write_manifest(workspace: Path, manifest: dict[str, Any]) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    path = _manifest_path(workspace)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def _requested_embedding_model(args) -> str:
    if args.embedding_model:
        return str(Path(args.embedding_model).expanduser().resolve())
    return str(default_model_path().expanduser().resolve())


def _workspace_ready(workspace: Path) -> bool:
    return (
        (workspace / INDEX_REL).exists()
        and (workspace / EMBEDDINGS_REL).exists()
        and (workspace / EMBEDDING_META_REL).exists()
        and (workspace / SLIDES_REL).is_dir()
        and any((workspace / SLIDES_REL).glob("*.png"))
    )


def _can_reuse(
    workspace: Path,
    source_hash: str,
    use_vision: bool,
    embedding_model: str,
) -> bool:
    if not _workspace_ready(workspace):
        return False
    manifest = _read_manifest(workspace)
    if not manifest:
        return False
    if manifest.get("source_sha256") != source_hash:
        return False
    if bool(manifest.get("vision_requested")) != bool(use_vision):
        return False
    if str(manifest.get("embedding_model_path") or "") != embedding_model:
        return False
    try:
        meta = get_meta(workspace / INDEX_REL)
        return bool(meta.get("ok") and meta.get("biencoder_ready"))
    except Exception:
        return False


def _self_check(workspace: Path, meta: dict[str, Any]) -> dict[str, Any]:
    if not meta.get("biencoder_ready"):
        return {
            "ok": False,
            "error": f"BiEncoder 未就绪：{meta.get('biencoder_error') or '未知错误'}",
        }
    title = str(meta.get("title") or "").strip()
    if not title:
        return {"ok": False, "error": "索引中没有可用标题，无法执行自检检索。"}
    slides = int(meta.get("slides") or meta.get("slide_count") or 0)
    top_k = max(1, min(3, slides or 3))
    result = search_knowledge(
        query=title,
        top_k=top_k,
        mode="search",
        index_path=workspace / INDEX_REL,
    )
    routes = result.get("routes") or {}
    ok = bool(result.get("ok") and result.get("count"))
    return {
        "ok": ok,
        "query": title,
        "hits": result.get("count", 0),
        "route_counts": {
            "bm25": len(routes.get("bm25") or []),
            "biencoder": len(routes.get("biencoder") or []),
        },
        "fusion": result.get("fusion", {}),
        "biencoder": {
            "available": bool((result.get("biencoder") or {}).get("available")),
            "model_name": (result.get("biencoder") or {}).get("model_name", ""),
            "query_ms": (result.get("biencoder") or {}).get("query_ms", 0.0),
        },
        "warning": result.get("warning", ""),
        "error": result.get("error", ""),
    }


def _summary(
    *,
    workspace: Path,
    source: Path,
    action: str,
    meta: dict[str, Any],
    manifest: dict[str, Any],
    self_check: dict[str, Any],
) -> dict[str, Any]:
    return {
        "ok": bool(self_check.get("ok")),
        "action": action,
        "workspace": str(workspace),
        "source": str(source),
        "source_copy": str(workspace / SOURCE_COPY_REL),
        "title": meta.get("title", ""),
        "slides": meta.get("slides", meta.get("slide_count", 0)),
        "chunks": meta.get("chunk_count", 0),
        "images": meta.get("image_count", 0),
        "captions": meta.get("caption_count", 0),
        "vision_requested": bool(manifest.get("vision_requested")),
        "vision_enabled": bool(meta.get("caption_count")),
        "retrieval": meta.get("retrieval", ""),
        "recall_per_route": meta.get("recall_per_route", 10),
        "fusion": meta.get("fusion", ""),
        "embedding_model": meta.get("embedding_model", ""),
        "embedding_dimension": meta.get("embedding_dimension", 0),
        "index_path": str(workspace / INDEX_REL),
        "embeddings_path": str(workspace / EMBEDDINGS_REL),
        "slides_dir": str(workspace / SLIDES_REL),
        "indexed_at": meta.get("indexed_at", ""),
        "self_check": self_check,
        "next": {
            "search": (
                f'& "<python>" "{Path(__file__).resolve()}" search '
                f'--workspace "{workspace}" --query "你的问题" --top-k 10'
            ),
            "slide": (
                f'& "<python>" "{Path(__file__).resolve()}" slide '
                f'--workspace "{workspace}" --slide 1'
            ),
        },
    }


def cmd_build(args) -> int:
    source = Path(args.pptx).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"找不到 PPTX：{source}")
    if source.suffix.lower() != ".pptx":
        raise ValueError("只支持 .pptx 文件（不是 .ppt）。")

    workspace = _new_workspace(source, args.out)
    source_hash = _sha256_file(source)
    use_vision = not args.no_vision
    requested_model = _requested_embedding_model(args)
    old_manifest = _read_manifest(workspace)

    # Protect a workspace from being silently overwritten by a different deck.
    if (
        old_manifest
        and old_manifest.get("source_sha256") != source_hash
        and old_manifest.get("source") != str(source)
        and not args.force
    ):
        raise RuntimeError(
            f"工作区 {workspace} 已属于另一个 PPTX：{old_manifest.get('source')}。"
            "请换一个 --out，或显式加 --force。"
        )

    if _can_reuse(workspace, source_hash, use_vision, requested_model) and not args.force:
        if not (workspace / SOURCE_COPY_REL).exists():
            shutil.copy2(source, workspace / SOURCE_COPY_REL)
        meta = get_meta(workspace / INDEX_REL)
        self_check = _self_check(workspace, meta)
        manifest = _read_manifest(workspace)
        _json_dump(_summary(
            workspace=workspace,
            source=source,
            action="reused",
            meta=meta,
            manifest=manifest,
            self_check=self_check,
        ))
        return 0 if self_check.get("ok") else 1

    workspace.mkdir(parents=True, exist_ok=True)
    source_changed = not old_manifest or old_manifest.get("source_sha256") != source_hash
    force_render = bool(args.force_render or source_changed)

    result = build_index(
        source,
        index_path=workspace / INDEX_REL,
        slides_dir=workspace / SLIDES_REL,
        cache_path=workspace / VISION_CACHE_REL,
        use_vision=use_vision,
        force_render=force_render,
        no_render=False,
        workers=args.workers,
        caption_model="",
        original_source=str(source),
        use_embedding=True,
        embedding_model=args.embedding_model or None,
        embedding_device=args.embedding_device or None,
        embedding_batch_size=args.embedding_batch_size,
        embeddings_path=workspace / EMBEDDINGS_REL,
        embedding_meta_path=workspace / EMBEDDING_META_REL,
    )
    del result
    if (workspace / SOURCE_COPY_REL).resolve() != source:
        shutil.copy2(source, workspace / SOURCE_COPY_REL)

    meta = get_meta(workspace / INDEX_REL)
    manifest = {
        "format": 1,
        "skill": "pptx-rag",
        "source": str(source),
        "source_name": source.name,
        "source_sha256": source_hash,
        "source_size": source.stat().st_size,
        "workspace": str(workspace),
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "vision_requested": use_vision,
        "vision_enabled": bool(meta.get("caption_count")),
        "caption_count": meta.get("caption_count", 0),
        "slide_count": meta.get("slides", meta.get("slide_count", 0)),
        "embedding_model_path": requested_model,
        "embedding_model": meta.get("embedding_model", ""),
        "embedding_dimension": meta.get("embedding_dimension", 0),
    }
    _write_manifest(workspace, manifest)
    self_check = _self_check(workspace, meta)
    _json_dump(_summary(
        workspace=workspace,
        source=source,
        action="built",
        meta=meta,
        manifest=manifest,
        self_check=self_check,
    ))
    if not self_check.get("ok"):
        print("自检检索未通过；请检查上面的 self_check.error。", file=sys.stderr)
    return 0 if self_check.get("ok") else 1


def _resolve_existing_workspace(value: str | None) -> Path:
    if value:
        workspace = Path(value).expanduser().resolve()
        if not (workspace / INDEX_REL).exists():
            raise FileNotFoundError(
                f"工作区没有索引：{workspace}。先运行 build，或检查 --workspace。"
            )
        return workspace
    root = _workspace_root()
    candidates = []
    if root.exists():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / INDEX_REL).exists():
                candidates.append(child.resolve())
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"在 {root} 下没有找到已建好的 PPTX 工作区。先运行 build --pptx。"
        )
    names = ", ".join(str(path) for path in candidates)
    raise RuntimeError(
        f"找到多个 PPTX 工作区，请用 --workspace 指定：\n{names}"
    )


def cmd_search(args) -> int:
    workspace = _resolve_existing_workspace(args.workspace)
    query = " ".join([args.query] + list(args.keywords or [])).strip()
    if not query:
        raise ValueError("query 不能为空。")
    result = search_knowledge(
        query=query,
        top_k=args.top_k,
        mode="search",
        index_path=workspace / INDEX_REL,
    )
    result["workspace"] = str(workspace)
    _json_dump(result)
    return 0 if result.get("ok") else 1


def cmd_slide(args) -> int:
    workspace = _resolve_existing_workspace(args.workspace)
    result = search_knowledge(
        slide=args.slide,
        mode="slide",
        index_path=workspace / INDEX_REL,
    )
    result["workspace"] = str(workspace)
    _json_dump(result)
    return 0 if result.get("ok") else 1


def cmd_outline(args) -> int:
    workspace = _resolve_existing_workspace(args.workspace)
    result = search_knowledge(
        mode="outline",
        index_path=workspace / INDEX_REL,
    )
    result["workspace"] = str(workspace)
    _json_dump(result)
    return 0 if result.get("ok") else 1


def cmd_info(args) -> int:
    workspace = _resolve_existing_workspace(args.workspace)
    meta = get_meta(workspace / INDEX_REL)
    payload = {
        "ok": bool(meta.get("ok")),
        "workspace": str(workspace),
        "manifest": _read_manifest(workspace),
        "index": meta,
        "artifacts": {
            "index": (workspace / INDEX_REL).exists(),
            "embeddings": (workspace / EMBEDDINGS_REL).exists(),
            "embedding_meta": (workspace / EMBEDDING_META_REL).exists(),
            "slides": len(list((workspace / SLIDES_REL).glob("*.png")))
            if (workspace / SLIDES_REL).exists() else 0,
            "source_copy": (workspace / SOURCE_COPY_REL).exists(),
        },
    }
    _json_dump(payload)
    return 0 if payload.get("ok") else 1


def cmd_list(args) -> int:
    root = _workspace_root()
    items = []
    if root.exists():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / INDEX_REL).exists():
                manifest = _read_manifest(child)
                items.append({
                    "workspace": str(child.resolve()),
                    "source": manifest.get("source", ""),
                    "title": get_meta(child / INDEX_REL).get("title", ""),
                    "source_sha256": manifest.get("source_sha256", ""),
                    "slides": manifest.get("slide_count", 0),
                })
    _json_dump({
        "ok": True,
        "workspace_root": str(root),
        "workspaces": items,
    })
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Any-PPTX RAG: BM25 + Qwen3-Embedding BiEncoder (per-deck local workspace)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="构建某个 .pptx 的本地索引")
    build.add_argument("--pptx", required=True, help="源 .pptx 文件路径")
    build.add_argument(
        "--out",
        default="",
        help="索引工作区；默认 <cwd>/.pptx-rag/<PPT文件名>-<路径hash>",
    )
    build.add_argument(
        "--no-vision",
        action="store_true",
        help="不调用 DeepSeek 图片理解模型；只索引文字/表格/备注。适合零 API 消耗。",
    )
    build.add_argument("--force", action="store_true", help="忽略已有索引，强制重建")
    build.add_argument("--force-render", action="store_true", help="强制用 PowerPoint 重导页面图片")
    build.add_argument("--workers", type=int, default=4, help="画面说明并发数")
    build.add_argument("--embedding-model", default="", help="覆盖本地 embedding 模型目录")
    build.add_argument("--embedding-device", default="", help="cuda / cpu，默认自动")
    build.add_argument("--embedding-batch-size", type=int, default=4)
    build.set_defaults(handler=cmd_build)

    search = sub.add_parser("search", help="混合检索：BM25 + BiEncoder 各 top10 → RRF")
    search.add_argument("--workspace", default="")
    search.add_argument("--query", default="", help="检索问题/关键词")
    search.add_argument("--top-k", type=int, default=10, help="最终返回页数 1~10")
    search.add_argument("keywords", nargs="*", help="检索问题/关键词（与 --query 二选一）")
    search.set_defaults(handler=cmd_search)

    slide = sub.add_parser("slide", help="读取某一页的完整原文")
    slide.add_argument("--workspace", default="")
    slide.add_argument("--slide", type=int, required=True)
    slide.set_defaults(handler=cmd_slide)

    outline = sub.add_parser("outline", help="查看目录")
    outline.add_argument("--workspace", default="")
    outline.set_defaults(handler=cmd_outline)

    info = sub.add_parser("info", help="查看索引、模型与文件状态")
    info.add_argument("--workspace", default="")
    info.set_defaults(handler=cmd_info)

    listing = sub.add_parser("list", help="列出默认工作区根目录下的所有课件索引")
    listing.set_defaults(handler=cmd_list)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    force_utf8()
    args = parse_args(argv)
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        print("已取消。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"错误：{type(exc).__name__}: {exc}", file=sys.stderr)
        if env_or_registry("PPTX_RAG_DEBUG"):
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
