# Week10：联网搜索 Agent

使用 Python 标准库调用 OpenAI Responses API。Agent 根据输入问题使用托管的 web_search 工具联网检索、阅读并整理回答，最后输出引用链接；限制每次最多 4 次工具调用。不把普通模型回答冒充联网结果。

## 运行

Python 3.10+，无需安装其他 Python 包。需要有 API 权限和额度的 OpenAI API Key，以及可联网的环境。不要把密钥写入源码或提交 Git。

Windows PowerShell（当前会话）：

```powershell
$env:OPENAI_API_KEY = "your-key"
python agent.py "Android PSS 与 RSS 的区别是什么？" --output result.md
```

Linux/macOS：

```bash
export OPENAI_API_KEY="your-key"
python agent.py "Android PSS 与 RSS 的区别是什么？" --output result.md
```

如果默认模型不在账户权限中，通过 `--model` 指定账户可用、支持 web_search 的模型（默认 gpt-6.2-sol）。服务可能收费。

## 验证

```bash
python -m unittest -v test_agent
```

离线单元测试检查工具请求、真实搜索调用的判断及引用处理。测试数据是模拟响应，不等同于真实联网搜索；实际 API 验证需要用户自己的可用 API 服务。

接口文档：https://developers.openai.com/api/docs/guides/tools-web-search
