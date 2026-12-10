# 验证环境

- Python 3.12，OpenAI Python SDK 3.46.0。
- 本机 Ollama 0.40.x，已安装 `qwen2.5-coder:14b`。用 `ollama list` 查看模型，用 `ollama show qwen2.5-coder:14b` 查看工具能力。
- Ollama 未监听默认端口时，程序会报告连接失败。可单独运行 `ollama serve`，再用 `Invoke-RestMethod http://127.0.0.1:11434/api/version` 检查服务是否已监听。本次端到端验证用独立进程监听本地 11435 端口，入口通过 `--base-url` 指定该地址，并使用仅供本地 Ollama 的占位 Key。
- 实测模型声明支持工具调用，但部分响应把调用放入 `message.content`。用 `ollama show --template qwen2.5-coder:14b` 可确认模板中的调用标签。程序为该模型补充模板格式提示，并兼容完整的正文调用 JSON。
