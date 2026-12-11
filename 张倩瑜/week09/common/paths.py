"""定位本仓库、风险引擎源码，以及第 7 / 第 8 周的 checkpoint。"""

from __future__ import annotations

import os
from pathlib import Path

WEEK09 = Path(__file__).resolve().parents[1]
STUDENT = WEEK09.parent
WEEK07 = Path(os.environ.get("WEEK07_ROOT", STUDENT / "week07"))
WEEK08 = Path(os.environ.get("WEEK08_ROOT", STUDENT / "week08"))
RISK_ENGINE = Path(os.environ.get("RISK_ENGINE_ROOT", WEEK09 / "vendor" / "risk-engine"))

IE_CKPT = WEEK07 / "outputs" / "l2_bert.pt"
BI_CKPT = WEEK08 / "outputs" / "checkpoints" / "biencoder_cosine_best.pt"
CROSS_CKPT = WEEK08 / "outputs" / "checkpoints" / "crossencoder_best.pt"


def repo_source_roots() -> list[Path]:
    roots = []
    for rel in ("core/src/main", "app/src/main"):
        p = RISK_ENGINE / rel
        if p.is_dir():
            roots.append(p)
    return roots
