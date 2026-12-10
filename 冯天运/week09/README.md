# 第九周作业 · 大模型计算器

输入自然语言问题，模型生成算式并选择 `calculate` 工具。Python 完成计算，模型根据工具结果给出带单位的答案。终端显示工具名、算式、计算结果和最终回答。

## 源码阅读顺序

在编辑器里打开作业目录，按下面的顺序阅读。也可以在 PowerShell 中使用 `Get-Content -Encoding UTF8 .\main.py` 查看入口文件。

1. 从 `main.py` 的 `run_agent()` 入手。沿着首次请求、接收 `tool_calls`、执行工具、按 `tool_call_id` 回填和再次请求的顺序读一遍。
2. 跟进同一个文件的 `execute_call()`，再读 `calculator.py` 的 `TOOL_SPEC`、`calculate()` 和 `_evaluate()`。以 `2*(3+4)` 为例，观察语法树如何让括号里的加法先求值。
3. 最后读 `test_calculator.py` 的 `AgentTest`。测试预先安排了三轮模型响应，可以跟着每轮请求里的 `messages` 检查调用和结果是怎么配对的。

## 运行

在本目录安装依赖。如果当前 Python 环境已安装 OpenAI SDK，可以直接运行。

```powershell
python -m pip install -r requirements.txt
```

默认连接本机 Ollama 的 `http://127.0.0.1:11434/v1`，使用 `qwen2.5-coder:14b`，无需 API Key。用 `ollama list` 确认已安装的模型。若 Ollama 服务未启动，在另一个终端运行 `ollama serve`。

```powershell
python -X utf8 -B main.py "每件 199 元，打八五折，买 3 件一共多少钱？"
python -X utf8 -B main.py "0.1 加 0.2 等于多少？"
python -X utf8 -B main.py "10 除以 0 等于多少？"
```

预期分别得到 `507.45 元`、`0.3` 和除零错误说明。模型会自行选择等价的算式和回答措辞。

折扣题的实测中，模型传入 `199*(1-15/100)*3`，工具返回 `507.45`，模型读到结果后回答“买 3 件一共 507.45 元”。

用其他支持原生工具调用的模型时，可以传 `--model` 和 `--base-url`，也可以设置 `LLM_MODEL` 和 `LLM_BASE_URL`。使用外部 API 时，在当前终端配置 `LLM_API_KEY`。

## 对照课件

课件第 9 页的循环和第 26–29 页的 Function Calling 报文对应以下实现。

1. `calculator.py` 定义工具名、用途和参数的 JSON Schema。工具接收一条表达式，支持整数、小数、正负号、括号和四则运算。模型会把百分数转成除以 100 的算式。
2. `main.py` 将工具清单随请求发给模型，从模型的 `tool_calls` 读取工具名和参数。Python 用 AST 白名单解析算式，以 `Decimal` 计算，保留最多 28 位有效数字。
3. 程序先追加含 `tool_calls` 的 assistant 消息，再为每个调用发出一条具有匹配 `tool_call_id` 的 tool 消息。模型可依据工具错误修正参数，也可以依据成功结果直接回答。工具最多执行四轮，达到上限时请模型根据已有结果收尾。

本机 Ollama 上的 `qwen2.5-coder` 有时会把工具请求放进响应正文。程序优先使用原生 `tool_calls`。当该模型在正文开头输出完整的计算工具 JSON 时，程序按课件第 13 页的文本解析思路处理，终端会显示 `[调用格式] Qwen 正文 JSON`。这两种入口都通过同一份参数校验、计算和结果回填逻辑。

## 验证

```powershell
python -X utf8 -B -m unittest -v
```

测试无需模型服务，覆盖小数、运算优先级、非法算式、参数校验、同一轮的多个调用、错误回填、工具轮次上限和 Qwen 正文兼容路径。
