"""子代理工作进程（subprocess 隔离模式用）。

协议（单向）：
    stdin  ← 一整份 JSON：{"run_id", "spec": {...}, "policy": {...}}
    stdout → 最后一行是一整份 JSON：{"status": "done"|"failed"|"timeout",
                                      "answer", "structured", "steps", "usage", ...}

为什么另起一个解释器进程而不是线程：
    线程共享进程内存（同一个 TicketBoard、同一份 Python 对象），
    进程隔离把「子代理崩了会不会带崩父代理」「子代理能不能顺手改父级内存」
    这两件事从根上分开；代价是启动一次解释器（约 0.2~0.5 秒）和一次 JSON 序列化。
    进程的 cwd 是独立临时目录（agent._run_in_subprocess 里创建），
    所以子代理「按相对路径写文件」也落不到父级目录里。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import Policy, run_subagent  # noqa: E402
from subagent import SubagentRun, SubagentSpec, TicketBoard  # noqa: E402


def main() -> int:
    raw = sys.stdin.buffer.read().decode("utf-8")
    payload = json.loads(raw)
    spec = SubagentSpec(**payload["spec"])
    if payload.get("offline"):
        from llm_client import make_offline_llm
        llm = make_offline_llm()
    else:
        from llm_client import chat as llm

    # 进程里的子代理：深度与剩余层数由父级传入（父级 max_depth=1 → 这里是 0，不能再派）
    pol = Policy(max_depth=int(payload["policy"].get("max_depth", 0)),
                 enable_delegation=int(payload["policy"].get("max_depth", 0)) >= 1,
                 parent_tools=tuple(payload["policy"]["parent_tools"]),
                 sub_max_steps=int(payload["policy"]["sub_max_steps"]),
                 sub_timeout_s=spec.timeout_s, isolation="subprocess")
    board = TicketBoard()
    run = SubagentRun(id=payload.get("run_id") or "tm-sub", spec=spec,
                      depth=int(payload.get("depth", 1)),
                      parent_id=None, isolation="subprocess")
    run_subagent(run, policy=pol, board=board, llm=llm, parent_turns=None, emit=None)
    out = {"status": run.status, "answer": run.answer, "structured": run.structured,
           "steps": run.steps, "usage": run.usage, "error": run.error,
           "schema_retried": run.schema_retried}
    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())