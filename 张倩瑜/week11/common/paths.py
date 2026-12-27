"""定位 week11，以及旁边的 week09 / week10。"""

from __future__ import annotations

from pathlib import Path

WEEK11 = Path(__file__).resolve().parents[1]
STUDENT = WEEK11.parent
WEEK09 = STUDENT / "week09"
WEEK10 = STUDENT / "week10"
OUTPUTS = WEEK11 / "outputs"
