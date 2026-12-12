# week09 验证记录

作业位置：`E:\AI课程\hub-CDtc\张锦泽\week09`。

验证范围：Python 语法、计算器单元测试、工具调用循环、本机模拟 HTTP 服务和离线演示。真实大模型 API 尚未配置密钥，因此没有进行真实模型联网测试。

日期：2026-12-12。运行环境：Windows、Python 3.12.15；代码仅使用标准库。

## 已完成验证

| 检查 | 结果 |
|---|---|
| 语法检查 | calculator.py、main.py、demo.py 和两个测试脚本全部通过 |
| 算术测试 | 7 项通过：优先级、括号、小数精度、符号、整数幂、除零和非法输入等 |
| 工具调用测试 | 11 项通过：参数校验、调用 ID、多调用、多轮依赖、错误恢复、上限和对话历史等 |
| HTTP 集成测试 | 通过；向 127.0.0.1 临时服务发送两轮真实 HTTP 请求，计算 (12 + 6) / 2 并返回 9 |
| 离线演示 | 通过；依次执行 18 + 25 = 43、7 * 8 = 56、43 * 56 = 2408 |
| 总计 | 18 项测试全部通过，无跳过 |

从最终作业目录执行的命令：

```powershell
& 'E:\Miniconda\envs\py312\python.exe' -m compileall -q calculator.py main.py demo.py tests
& 'E:\Miniconda\envs\py312\python.exe' -m unittest discover -s tests -v
& 'E:\Miniconda\envs\py312\python.exe' main.py --demo
```

本机测试输出保留在 `verification_output/tests.log` 和 `verification_output/demo.log`，该目录不提交到 Git。复现测试不需要 API Key，也不会请求外部服务。

## 尚未验证

没有实际请求真实大模型服务，因此没有声称某个真实模型已经成功选择工具或给出回答。HTTP 集成测试只模拟远端回复，离线演示也明确使用预设回复。配置 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL` 后，可以按 README 运行真实调用；需选择支持 Chat Completions 原生工具调用的模型。
