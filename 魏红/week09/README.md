# Week09 作业：给 Agent 接入新工具

在课上投研 Agent 的基础上（`common/ harness/ modes/ tools/` 沿用课程代码），新增两个工具：

| 工具 | 文件 | 说明 |
|---|---|---|
| `detect_language` | `tools/langid.py` | 把第三周训练的字符级 RNN 语种分类器（`models/langid_rnn_v8.pt`）封装成工具；返回语种、置信度、次选，并写明"8 类闭集"的能力边界 |
| `calculate` | `tools/calculator.py` | 计算器。不用 `eval`，用 `ast` 白名单求值；限制表达式长度、乘方指数、整数位数 |

## 改动点
- `tools/registry.py`：import、`TOOL_IMPLS`、`TOOL_SPECS` 三处同时加（只加一边会"模型不知道"或"调了没有实现"）。
- `modes/cli/toolcli.py`、`modes/cli/runner.py`：加 `lang`、`calc` 子命令并进白名单。
- `modes/mcp/server.py`：加两个 `@mcp.tool`，启动前在主线程 `langid.warmup()`。
- `selfcheck.py`：离线自检。

## 验证
```powershell
python selfcheck.py          # 不联网，23 项
python tools/calculator.py "round(1480*300*1.005, 2)"
python tools/langid.py "El Banco Central elevó las tasas de interés."
```
- 离线自检 23 项全部通过：工具 17 项（计算正常/除零/注入/指数爆炸/变量/百分号/空，语种 es/ja/zh/en/过短/无字母，注册表）+ 用假模型驱动真实 ReAct 循环 5 项（先判语种、再用观察里的置信度计算）。
- CLI 子命令 `lang`、`calc` 手工跑通。
- **没验证**：真实大模型问答——本机调用网关返回了非标准响应（`'str' object has no attribute 'usage'`），未能跑通 `main.py`；MCP 模式只改了代码，没有实际启动联调。

## 已知局限
- 语种模型只认 8 种语言，法语会被归到 pt/es/en（实测一句法语被判成 pt，置信度 0.78）。
- 计算器只做纯算术，不处理单位和百分号。
