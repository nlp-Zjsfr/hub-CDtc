---
name: performance-version-compare
description: 对比 Android Unity 游戏新旧版本的启动时长、FPS、Jank、BigJank 与 PSS 内存指标，生成中文性能测试结论。用于版本回归、性能报告和 PerfDog 汇总数据对比。
---

# 性能版本对比

1. 确认两份版本数据使用同设备、同场景、同采样口径。只比较同口径的 PSS；不可把含 swap 与不含 swap 的指标混用。
2. 将基准版本与候选版本的汇总值传给 `scripts/run.py`。输入见 `examples/sample.json`（项目目录）。按原指标单位输出差值；相对变化率为 (候选−基准)/基准×100%。
3. FPS 越高越好；首启、冷启、Jank、BigJank、Avg/Peak Memory 越低越好。先写变化绝对值，再写带符号百分比。基准值为 0 时不计算百分比；缺失值明确标为缺失。
4. 默认相对变化幅度不超过 3% 的指标标记为基本持平；这是演示阈值而非正式业务风险门槛。用户提供专用规则时优先采用其规则。
5. 数据不足或测试条件不同，不下确定性结论；不编造指标、原因或测试结果。报告保留基准与候选版本名称、设备、场景和口径，并列出需要复核的指标。

运行此 Skill 的入口为 `scripts/run.py`，接收一个 UTF-8 JSON 文件路径，向标准输出写 Markdown 报告。
