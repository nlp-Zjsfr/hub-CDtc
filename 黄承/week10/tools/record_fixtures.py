"""
录制离线样例：把若干次**真实联网**的工具响应存进 fixtures.json。

为什么样例要录而不是手编：
  手写的假数据字段少、格式对不上，学生照着离线样例写的解析代码，联网后立刻崩。
  录下来的是真实响应（含当时的失败态），离线在线一个样。

用法（需要联网）：
  python tools/record_fixtures.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import registry  # noqa: E402
from tools import mock_store  # noqa: E402

OUT = Path(__file__).resolve().parent / "fixtures.json"

# 覆盖面：搜索（成功）、抓页（成功）、时间、计算、以及一次「搜不到」的失败态。
SAMPLES: list[tuple[str, dict]] = [
    ("web_search", {"query": "DeepSeek V4 发布时间", "top_k": 5, "engine": "auto"}),
    ("web_search", {"query": "zqxwcevbnmasdfghjkl", "top_k": 3, "engine": "auto"}),
    ("get_current_time", {"timezone_name": "Asia/Shanghai"}),
    ("calculate", {"expression": "(1234-987)/987*100"}),
    ("calculate", {"expression": "sqrt(2)*100"}),
]


def main() -> int:
    # 录制必须绕过 mock，否则会把「上次录的样例」又录回来。
    mock_store.enabled = lambda: False  # type: ignore[assignment]
    fixtures = []
    for tool, args in SAMPLES:
        print(f"录制 {tool}({args}) ...", flush=True)
        result = registry.dispatch(tool, args)
        result.pop("mock", None)
        fixtures.append({"tool": tool, "args": args, "result": result})

    payload = {
        "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "note": "record_fixtures.py 联网录制的真实工具响应，供离线 mock 模式回放。",
        "fixtures": fixtures,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {OUT}（{len(fixtures)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
