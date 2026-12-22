"""命令行入口：python -m agent "你的问题" """
import argparse
import json

from . import config, llm
from .loop import run_agent


def main() -> int:
    ap = argparse.ArgumentParser(description="联网搜索 Agent（Claude Sonnet）")
    ap.add_argument("question", help="要问的问题")
    ap.add_argument("--max-steps", type=int, default=config.DEFAULT_MAX_STEPS)
    ap.add_argument("--model", default=None, help=f"模型名（默认 {config.DEFAULT_MODEL}）")
    ap.add_argument("--json", action="store_true", help="输出完整轨迹 JSON")
    args = ap.parse_args()

    try:
        traj = run_agent(args.question, max_steps=args.max_steps, model=args.model)
    except llm.LLMConfigError as e:
        print(f"[配置错误] {e}")
        return 2

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"[模型] {traj.model}")
        for s in traj.steps:
            flag = "OK" if s.ok else "ERR"
            obs = s.observation.replace("\n", " | ")[:160]
            print(f"  [{flag}] 第 {s.step} 步 {s.tool} {s.args} -> {obs}")
        print(f"[答案] {traj.final_answer}")
        print(f"[统计] {len(traj.steps)} 步 / {traj.total_ms}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
