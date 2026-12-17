# 单轮联网 Agent

第十周作业：DeepSeek 负责理解问题、选择工具；Python 执行联网搜索或计算，再把工具结果交回模型组织答案。
所有核心代码集中在 `main.py`，没有前端页面、离线演示或对话历史。

## 运行

在 `homework_agent` 目录打开终端，激活已有环境：

```bash
source .venv/bin/activate
```

直接输入一次问题，回答后退出：

```bash
python main.py
```

也可以把问题直接写在命令中：

```bash
python main.py '用一句话解释什么是 Agent'
python main.py '计算 (120-100)/100*100' --verbose
python main.py '搜索近期人工智能新闻，注明报道日期和来源' --search --verbose
```

默认由模型判断是否调用工具。`--search` 强制第一步搜索，`--verbose` 打印工具名称和参数。
每次运行独立处理一个问题；同一个任务内部可以连续搜索、计算。

## 文件

| 文件 | 用途 |
| --- | --- |
| `main.py` | 配置读取、工具声明、搜索、计算、Agent循环和命令行入口 |
| `requirements.txt` | 运行依赖 |
| `.env` | 本机密钥，已保留原配置，不提交作业 |
| `.env.example` | 不含密钥的配置模板，可随作业提交 |
| `.gitignore` | 忽略密钥、虚拟环境和缓存 |

新环境先运行 `python -m pip install -r requirements.txt`，再将 `.env.example` 复制为 `.env` 填写密钥。
官方模型与搜索可复用同一密钥；若用中转平台，需确认它支持工具调用，搜索密钥可能需要另配官方密钥。
环境变量优先于 `.env`。

## 阅读代码

按 `TOOLS → calculate → web_search → ask → main` 的顺序阅读：

1. `TOOLS` 告诉模型可用工具及参数格式。
2. `calculate` 用 AST 和 Decimal 计算加减乘除，不执行任意代码。
3. `web_search` 调用 DeepSeek Search API，最多返回3条标题、日期、链接和摘要。
4. `ask` 每次创建新的消息列表，循环执行“模型选择工具 → Python执行 → 结果返回模型”。
5. `main` 接收终端输入、加载配置并打印答案和来源。

最多进行3轮工具交互、执行6次工具，最后额外请求一次总结，防止无限调用。
计算器使用28位有效数字算术；百分数写为 `/100`，不支持函数、乘方、科学计数法或单位。
搜索返回摘要，不保证拿到全文。网络失败、没有结果或证据不足时应如实说明。

## 验证

下面两条命令可分别验收计算器与联网能力，会使用配置的 API 额度：

```bash
python main.py '调用计算器计算 0.1+0.2，并回答结果' --verbose
python main.py '搜索 DeepSeek 官方 API 文档，给出一个来源链接' --search --verbose
```

预期：第一条出现 `calculate` 调用并返回 `0.3`；第二条出现 `web_search` 调用并列出真实来源。
若模型请求超时，可以重新执行命令。
