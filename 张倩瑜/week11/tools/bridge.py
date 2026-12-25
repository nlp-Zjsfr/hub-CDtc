"""把 week09 / week10 的工具接到 week11。

两周各自有一份 `tools`、`common` 包，不能同时放进 sys.path 再 import。
这里按周切换模块缓存：调用哪一周，就只让那一周的包可见，返回后再把 week11 的包放回去。
模型与索引只在第一次调用时加载，之后走缓存。
"""

from __future__ import annotations

import sys
from pathlib import Path

from common.paths import WEEK09, WEEK10, WEEK11

_COLLIDE = ("common", "tools", "knowledge", "harness", "modes", "skills", "memory")
_RUNTIMES: dict[str, dict] = {}


def _top(name: str) -> str:
    return name.split(".", 1)[0]


def _pop_collide() -> dict:
    saved = {}
    for name in list(sys.modules):
        if _top(name) in _COLLIDE:
            saved[name] = sys.modules.pop(name)
    return saved


def _modules_under(root: Path) -> dict:
    root = root.resolve()
    owned = {}
    for name, mod in list(sys.modules.items()):
        file = getattr(mod, "__file__", None)
        if not file:
            continue
        try:
            path = Path(file).resolve()
        except OSError:
            continue
        if path == root or root in path.parents:
            owned[name] = mod
    return owned


def _drop_under(root: Path) -> None:
    for name in list(_modules_under(root)):
        sys.modules.pop(name, None)


class _WeekRuntime:
    def __init__(self, key: str, root: Path):
        self.key = key
        self.root = root.resolve()
        self.cached: dict | None = None
        self.registry = None

    def _enter(self) -> tuple[dict, list[str]]:
        saved_mods = _pop_collide()
        saved_path = sys.path[:]
        sys.path.insert(0, str(self.root))
        if self.cached:
            sys.modules.update(self.cached)
        return saved_mods, saved_path

    def _leave(self, saved_mods: dict, saved_path: list[str]) -> None:
        self.cached = _modules_under(self.root)
        # week07 的 bio / model_paths 是顶层模块，文件不在 week09 目录下，一并留下。
        if self.key == "week09":
            for extra in ("bio", "model_paths"):
                if extra in sys.modules:
                    self.cached[extra] = sys.modules[extra]
        _drop_under(self.root)
        for extra in ("bio", "model_paths"):
            sys.modules.pop(extra, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path

    def registry_mod(self):
        saved_mods, saved_path = self._enter()
        try:
            if self.registry is None:
                from tools import registry as week_registry  # noqa: WPS433
                self.registry = week_registry
            return self.registry
        finally:
            self._leave(saved_mods, saved_path)

    def specs(self) -> list[dict]:
        saved_mods, saved_path = self._enter()
        try:
            if self.registry is None:
                from tools import registry as week_registry
                self.registry = week_registry
            return list(self.registry.get_specs())
        finally:
            self._leave(saved_mods, saved_path)

    def dispatch(self, tool: str, args: dict | None) -> dict:
        saved_mods, saved_path = self._enter()
        try:
            if self.registry is None:
                from tools import registry as week_registry
                self.registry = week_registry
            return self.registry.dispatch(tool, args)
        finally:
            self._leave(saved_mods, saved_path)


def runtime(week: str) -> _WeekRuntime:
    if week not in _RUNTIMES:
        root = WEEK09 if week == "week09" else WEEK10
        if not root.is_dir():
            raise FileNotFoundError(f"找不到 {week}：{root}")
        _RUNTIMES[week] = _WeekRuntime(week, root)
    return _RUNTIMES[week]


def week11_on_path() -> None:
    path = str(WEEK11)
    if path not in sys.path:
        sys.path.insert(0, path)
