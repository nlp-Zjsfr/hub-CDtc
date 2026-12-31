# 联网搜索 Agent

这是一个基于 DeepSeek Function Calling 的命令行 Agent。它可以根据用户的问题决定是否联网搜索，再结合搜索结果生成带来源的回答。模型选择工具后，工具调用与结果回填由本项目的 Python 代码完成。

## 实现流程

1. 程序将用户问题和 `web_search` 工具的描述发送给模型。
2. 模型判断是否需要搜索；需要时返回工具名和搜索词。
3. 程序调用 DeepSeek Search API，获取网页标题、摘要、链接和日期。
4. 程序将搜索结果作为工具消息返回给模型；模型可以继续调用工具或生成回答。
5. 达到工具调用上限后，程序要求模型根据已有结果直接回答，并说明信息不足的地方。

终端会显示模型发起的工具调用、搜索结果数量以及最终答案。是否搜索由模型判断，因此普通问题不一定会触发工具。

## 环境准备

- Python 3.9 或更高版本，无需安装第三方 Python 包。
- 可用的 DeepSeek API Key 和 API 额度。模型和搜索工具共用同一个密钥。

在 `week10` 目录创建 `.env` 文件，参照 `.env.example` 填写：

```text
DEEPSEEK_API_KEY=你的DeepSeek API Key
```

请勿把真实密钥提交到仓库。也可以设置同名系统环境变量；如果两者同时存在，环境变量优先。

## 运行

在 PowerShell 中进入本目录：

```powershell
cd C:\Users\fengj\Desktop\ai\hub-CDtc\冯嘉旺\week10
python main.py
```

看到启动提示后，输入问题，例如：

```text
最近有哪些人工智能新闻？请附上来源。
```

输入 `exit`、`quit` 或 `退出` 结束程序。每个问题独立处理，不保留前一个问题的对话上下文。

也可以直接在命令中提问：

```powershell
python main.py "请联网查询 DeepSeek 官方网站地址，附来源。"
```

默认最多执行 4 次工具调用，可通过参数调整：

```powershell
python main.py --max-steps 2 "最近有哪些人工智能新闻？"
```

## 项目结构

```text
week10/
├── main.py                         # 命令行入口
├── .env.example                    # 密钥配置示例
├── common/
│   └── llm_client.py               # 读取密钥、请求模型与 HTTP 接口
├── harness/
│   └── react.py                    # Agent 主循环
├── modes/
│   └── function_call/
│       └── runner.py               # Function Call 工具接入
└── tools/
    ├── registry.py                 # 工具定义、注册与分发
    └── search.py                   # 联网搜索工具
```

## 验证与注意事项

已通过模拟响应验证工具调用、结果回填和调用上限；也使用真实 API 验证了搜索后生成答案并返回来源的流程。搜索结果可能过时或有误，重要信息应查看原始来源；搜索失败或结果不足时，程序会把失败信息交给模型处理。

项目使用客户端直接调用的 [DeepSeek Search API](https://api-docs.deepseek.com/zh-cn/guides/search/)。搜索和模型 Token 都可能产生费用，具体计费以官方最新说明为准。模拟测试不调用 API，不产生费用。
