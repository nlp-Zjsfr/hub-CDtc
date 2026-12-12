# week09：计算器与大模型工具调用

通过兼容 OpenAI 的 Chat Completions 接口，让大模型选择计算器工具，由 Python 真正执行运算，再把结果交给模型生成中文回答。支持单次提问、连续对话、同轮多个工具调用和依赖前次结果的多轮计算。

## 文件

```text
week09/
├── calculator.py          # 算术求值及 calculate 工具的 JSON Schema
├── main.py                # HTTP 客户端、工具调度循环、命令行入口
├── demo.py                # 无需密钥的固定离线协议演示
├── requirements.txt       # 仅依赖 Python 3.10+ 标准库
├── README.md
└── tests/
    ├── test_calculator.py
    └── test_tool_calling.py
```

## 工具调用流程

1. 用户输入：`先分别计算 18 + 25 和 7 * 8，再计算两个结果的乘积。`
2. 程序把问题及 `tools` 中的函数说明传给模型，模型返回 `tool_calls`，其中包含函数名 `calculate`、JSON 参数和调用 ID。
3. Python 检查工具名及参数，实际执行 `calculate(expression)`。
4. 程序先保留模型的 `assistant.tool_calls` 消息，再追加 `role="tool"` 消息，使用相同的 `tool_call_id` 交回计算结果。
5. 模型可以继续请求计算，也可以根据结果生成最终回答。

示例工具参数为 `{"expression":"(18 + 25) * 3"}`，返回 `{"ok":true,"expression":"(18 + 25) * 3","result":"129"}`。接口结构参考 [OpenAI 工具调用文档](https://developers.openai.com/api/docs/guides/function-calling) 和 [Chat Completions API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)。

## 先运行无需密钥的演示

本机可在 PowerShell 执行：

```powershell
Set-Location 'E:\AI课程\hub-CDtc\张锦泽\week09'
$py = 'E:\Miniconda\envs\py312\python.exe'
& $py main.py --demo
```

在其他机器可将 `$py` 替换为已安装的 Python 3.10+。无需安装额外依赖。

演示会显示三次真实工具执行：`18 + 25 → 43`、`7 * 8 → 56`、`43 * 56 → 2408`。其中模型回复由 `DemoClient` 预设，**不是实际大模型推理**，只用于观察和验证工具调用协议。

## 接入真实大模型

配置三个环境变量。地址应填写服务的 API 根地址，程序会自动追加 `/chat/completions`。模型必须支持 Chat Completions 的 `tools/function` 调用；只支持 Responses 接口的模型不适用本作业入口。

```powershell
$env:OPENAI_BASE_URL = 'https://api.openai.com/v1'
$env:OPENAI_MODEL = '替换为服务商提供且支持工具调用的模型名'
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host '输入 API Key' -AsSecureString)).Password

& $py main.py '请计算 (18 + 25) * 3，并说明结果。'
```

使用其他兼容服务时，将 `OPENAI_BASE_URL` 和 `OPENAI_MODEL` 换为其地址及模型名。本项目只读取环境变量，不在代码中保存密钥。

连续对话：

```powershell
& $py main.py
```

例如先输入“计算 18 加 25”，再输入“把刚才的结果乘以 3”。程序保留对话上下文。输入 `exit` 或 `quit` 退出。

## 计算规则与错误处理

- 支持 `+ - * / **`、英文括号、正负号、小数和科学计数法；幂指数须为整数。
- 使用 `Decimal` 的 28 位有效数字精度，例如 `0.1 + 0.2` 返回 `0.3`。循环小数按该精度舍入。
- 使用 AST 白名单解释表达式，不使用 `eval` 或 `exec`；变量、函数调用、属性访问等不被执行。
- 表达式最多 200 个字符、64 个 AST 节点；整数幂指数绝对值最多 100，非零数值的十进制指数限制在 -100 到 100。
- 未知工具、非法 JSON、错误字段和除零都会成为 `ok=false` 的工具结果，供模型修正或解释。
- 默认最多 4 轮工具调用，每轮最多 8 个调用；最后允许再请求一次模型以生成回答。可通过 `--max-tool-rounds` 调整到 1–10。
- 网络超时、HTTP 错误、无效响应和空回复会明确报错，不输出密钥。请求失败不会覆盖已有的连续对话历史。

## 验证

```powershell
& $py -m compileall -q calculator.py main.py demo.py tests
& $py -m unittest discover -s tests -v
```

测试覆盖算术正确性、小数精度、非法代码、资源限制、工具参数检查、多工具和多轮调用、调用 ID 对应、错误修正、轮数上限、连续对话及缺失配置。HTTP 集成测试会短暂启动仅监听 `127.0.0.1` 的模拟服务，真实发送两轮 HTTP 请求，验证工具声明、结果回传和最终回答，然后关闭服务。

本次验证状态记录在 `verification_report.md`。本机未配置真实服务密钥，因此真实大模型联网调用尚未验证；离线演示和 HTTP 模拟测试不会伪装成真实模型测试。
