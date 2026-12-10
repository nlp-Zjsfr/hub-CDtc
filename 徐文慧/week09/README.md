# 第 9 周作业：计算器工具调用

> 模型负责决定「要不要算、算什么」；**数字由 Python 函数严谨求出**，不让模型心算。

## 怎么跑

```powershell
cd homework_calculator
pip install -r requirements.txt

# 1. 不花 Key：先验证计算器本身
python demo.py --selftest

# 2. 配模型
$env:LLM_API_KEY  = "sk-xxxx"
$env:LLM_BASE_URL = "https://api.deepseek.com"   # 可省略
$env:LLM_MODEL    = "deepseek-v4-flash"          # 可省略

# 3. 一次问答（会调用 calculate）
python demo.py "从 12.35 涨到 15.8，涨幅是百分之几？保留两位小数。"

# 4. 对照：不给工具，让模型自己算
python demo.py "请精确计算 123456789 * 987654321。" --no-tools

# 5. 同一批题：有工具 vs 无工具
python demo.py --compare
```

## 设计要点

1. **工具是 `calculate`**：`ast` 解析表达式，只允许数字和 `+ - * / ** %` 与括号，不用 `eval()`。
2. **循环是 Function Call**：模型返回 `tool_calls` → 执行函数 → 把结果塞回对话 → 没有 tool_calls 就收尾。
3. **工具返回即提示词**：成功写清精确结果；失败写原因和下一步，并明确「不要编造」。
4. **对照实验**：大数、小数百分比在无工具时容易算错；接上工具后答案可溯源到函数返回值。

## 文件

```
homework_calculator/
├── calc_tool.py      # 计算器工具 + schema
├── llm_client.py     # OpenAI 兼容客户端
├── agent.py          # ReAct 循环
├── demo.py           # 入口
└── requirements.txt
```
