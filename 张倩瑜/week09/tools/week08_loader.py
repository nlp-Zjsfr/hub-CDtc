"""按文件加载第 8 周模型。

week09 自己有 common 包，不能再 sys.path.insert(week08) 后 import common.model，
那样会拿到本项目的 common，而不是第 8 周的。
"""

from __future__ import annotations

import importlib.util
import os

from common.paths import WEEK08

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def _load(name: str, relative: str):
    path = WEEK08 / relative
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bert_dir():
    paths = _load("week08_model_paths", "common/model_paths.py")
    return paths.resolve_model_path(paths.BERT_MODEL_DIR)


def model_classes():
    module = _load("week08_lineage_model", "common/model.py")
    return module.BiEncoder, module.CrossEncoder
