# Week11：制作 Skill 并通过 Harness 加载使用

## 作业目标
实现一个工作中能用到的 Android Unity 游戏版本性能对比 Skill。输入两个版本的汇总数据，自动生成带差值、百分比、趋势和待复核项的 Markdown 结论。

- `skills/performance-version-compare/SKILL.md`：Skill 发现元数据和工作流程。
- `skills/performance-version-compare/scripts/run.py`：执行数据校验、指标计算与报告生成。
- `harness.py`：扫描 Skill 目录、读取 SKILL.md、按名称选择、加载指令、调度约定脚本并保存结果。
- `examples/sample.json`：虚构教学示例（不要作为真实业务数据提交）。
- `examples/report.md`：实际运行示例生成的报告。
- `test_harness.py`：端到端测试。

这是基础的本地 Python Harness：显式选择 Skill 及约定脚本，由程序而非大模型执行计算，无需 API key。它并未安装到 ChatGPT 的个人技能目录。另提供 --agent 模式，实际将 Skill 指令注入大模型上下文，模型调用 run_skill 后 Harness 运行真实脚本并回传报告；报告的数值始终以脚本为准。

## 使用方法

Python 3.10+，全部使用标准库，无需第三方依赖。在 week11 目录运行：

```bash
python harness.py --list
python harness.py --skill performance-version-compare --input examples/sample.json --output examples/report.md
python -m unittest -v test_harness
```

正式使用：复制 sample.json，替换版本、设备、测试场景、指标与示例标记；同一项目使用同样测试条件和统计口径。Jank/BigJank 先由测试人员统一为每 10 分钟次数。默认 3% 持平阈值只是课程演示用，可修改 threshold_percent，不替代项目正式性能基准。

## 安全范围
Harness 仅从本地可信 Skill 目录读取和启动约定的 Python 入口。不要把不可信 Skill 放入目录。测试条件不一致时失败退出；缺失指标保留缺失值，基准为零时不算百分比。

## 验证
实际执行 Harness、保存报告并通过测试后提交 week11 文件夹。测试覆盖正常报告、缺失值、零基准、口径不一致。

## 可选：接入真实大模型
使用支持 Chat Completions 工具调用的服务。先在当前终端配置 OPENAI_API_KEY、OPENAI_MODEL（以及可选的 HTTPS OPENAI_BASE_URL），再运行：

```bash
python harness.py --agent --input examples/sample.json --output examples/report.md
```

模型模式会向所配置的服务发送 Skill 指令及生成的报告；正式使用请先确认数据可以外发。未配置密钥的环境可执行默认本地模式。实际模型调用未验证；单元测试使用模拟模型响应验证工具协议，脚本与报告计算是真实执行。
