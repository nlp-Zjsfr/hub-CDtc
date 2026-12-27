"""Deterministic comparison tool for like-for-like performance metrics."""
import argparse
import json
import math
from pathlib import Path

METRICS = {
    "first_launch": ("首启", "s", False),
    "cold_launch": ("冷启", "s", False),
    "fps": ("Avg(FPS)", "FPS", True),
    "jank": ("Jank/10min", "次", False),
    "big_jank": ("BigJank/10min", "次", False),
    "avg_memory": ("Avg(Memory)", "MB", False),
    "peak_memory": ("Peak(Memory)", "MB", False),
}
CONDITIONS = ("device", "scenario", "memory_scope", "jank_scope")


def number(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"指标必须为非负有限数值或 null：{value!r}")
    return value


def compare(data):
    baseline, candidate = data["baseline"], data["candidate"]
    threshold = number(data.get("threshold_percent", 3))
    if threshold is None:
        raise ValueError("threshold_percent 不能为 null")
    for key in CONDITIONS:
        a, b = baseline.get(key), candidate.get(key)
        if not a or a != b:
            raise ValueError(f"测试条件缺失或不一致：{key} ({a!r} / {b!r})")
    if baseline["memory_scope"] != "PSS":
        raise ValueError("本 Skill 仅比较不含 swap 的 PSS 内存")
    if baseline["jank_scope"] != "per_10min":
        raise ValueError("本 Skill 仅接受已统一为每10分钟的卡顿次数")
    result = []
    for key, (name, unit, higher_better) in METRICS.items():
        old = number(baseline["metrics"].get(key))
        new = number(candidate["metrics"].get(key))
        if old is None or new is None:
            verdict, delta, percent = "数据缺失，待补测", None, None
        else:
            delta = new - old
            percent = delta / old * 100 if old else None
            if delta == 0 or percent is not None and abs(percent) <= threshold:
                verdict = "基本持平"
            elif (delta > 0) == higher_better:
                verdict = "优化"
            else:
                verdict = "劣化"
        result.append(dict(name=name, unit=unit, old=old, new=new,
                           delta=delta, percent=percent, verdict=verdict))
    return result


def render(data):
    rows = compare(data)
    a, b = data["baseline"], data["candidate"]
    lines = [
        "# 版本性能对比报告", "",
        f"- 版本：{a['version']} → {b['version']}",
        f"- 设备：{a['device']}；场景：{a['scenario']}",
        f"- 内存口径：{a['memory_scope']}（不含 swap）；卡顿：每 10 分钟",
        f"- 基本持平阈值：±{data.get('threshold_percent', 3)}%（非正式风险门槛）",
        "", "| 指标 | 基准 | 候选 | 变化（候选−基准） | 结论 |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rows:
        unit = row["unit"]
        old = f"{row['old']:.2f}{unit}" if row["old"] is not None else "缺失"
        new = f"{row['new']:.2f}{unit}" if row["new"] is not None else "缺失"
        change = "—" if row["delta"] is None else f"{row['delta']:+.2f}{unit}"
        if row["delta"] is not None:
            pct = f"{row['percent']:+.2f}%" if row["percent"] is not None else "基准为0，百分比不适用"
            change += f"（{pct}）"
        lines.append(f"| {row['name']} | {old} | {new} | {change} | {row['verdict']} |")
    lines.extend(["", "## 版本对比结论"])
    for row in rows:
        if row["delta"] is None:
            lines.append(f"- **{row['name']}：** 数据缺失，待补测。")
        else:
            pct = f"{row['percent']:+.2f}%" if row["percent"] is not None else "百分比不适用"
            lines.append(f"- **{row['name']}：** {row['old']:.2f}{row['unit']} → "
                         f"{row['new']:.2f}{row['unit']}，变化 {row['delta']:+.2f}{row['unit']}（{pct}），{row['verdict']}。")
    risks = [row["name"] for row in rows if row["verdict"] in ("劣化", "数据缺失，待补测")]
    lines.extend(["", "需复核：" + ("、".join(risks) if risks else "无明显劣化或缺失项。"),
                  "单次汇总不能证明真实波动原因；正式结论需结合重复测试及项目阈值。"])
    if data.get("demo"):
        lines.insert(2, "> 本报告使用虚构教学示例，不是真实项目测试数据。\n")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    print(render(json.loads(args.input.read_text(encoding="utf-8"))), end="")


if __name__ == "__main__":
    main()
