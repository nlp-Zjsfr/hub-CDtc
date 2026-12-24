"""命令行与双击入口。"""
import argparse
from pathlib import Path
import sys
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from harness import run, scan
from study_notes import save


def choose_file():
    import tkinter as tk
    from tkinter.filedialog import askopenfilename

    window = tk.Tk()
    window.withdraw()
    try:
        return askopenfilename(title="选择课件或学习材料", filetypes=[
            ("学习材料", "*.pptx *.md *.txt")])
    finally:
        window.destroy()


def page_range(text):
    try:
        first, _, last = text.partition("-")
        start, end = int(first), int(last or first)
        if 1 <= start <= end:
            return start, end
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("页码示例：14 或 13-21")


def main():
    parser = argparse.ArgumentParser(description="按需加载学习笔记 Skill，生成 Markdown 笔记")
    parser.add_argument("source", type=Path, nargs="?", help="PPTX、Markdown 或 TXT 文件")
    parser.add_argument("--task", default="整理学习笔记", help="用于匹配技能的任务描述")
    parser.add_argument("--pages", type=page_range, help="指定 PPTX 的页码范围")
    parser.add_argument("--out", type=Path, help="指定输出文件夹")
    parser.add_argument("--model", help="可选的本机 Ollama 模型名")
    parser.add_argument("--list", action="store_true", help="只列出技能索引")
    parser.add_argument("--open", action="store_true", help="完成后打开输出目录（Windows）")
    args = parser.parse_args()
    if args.list:
        for skill in scan(Path(__file__).parent / "skills"):
            print(skill.name, skill.description, skill.when_to_use)
        return 0
    if not args.source:
        selected = choose_file()
        if not selected:
            return 0
        args.source = Path(selected)
    source = args.source.resolve()
    try:
        notes = run(source, args.task, args.pages, args.model)
        if notes is None:
            return 0
        stem = source.stem
        if args.pages:
            stem += f"-p{args.pages[0]}-{args.pages[1]}"
        repo = Path(__file__).resolve().parents[2]
        base = repo.parent if repo.name == "hub-CDtc" else Path.home() / "Documents"
        folder = args.out or base / "学习笔记"
        path = save(notes, folder.resolve(), stem)
        print("[完成]", path)
        if sys.platform == "win32" and args.open:
            import os
            os.startfile(path.parent)
        return 0
    except (OSError, KeyError, BadZipFile, ParseError, ValueError, StopIteration) as exc:
        print(f"[失败] {exc}", file=sys.stderr)
        if args.model:
            print("请确认本机 Ollama 已启动、模型可用，或去掉 --model 用离线模式。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
