# 联网搜索 Agent 作业

一个基于 Claude Sonnet 的 ReAct Agent，可以调用两个工具：

| 工具 | 能力 | 实现 |
| --- | --- | --- |
| `web_search` | 联网搜索：返回标题、链接、摘要 | `requests` 抓取 Bing 搜索结果页，正则解析 `b_algo` 条目，解码跳转链接 |
| `read_page` | 读取网页正文：返回标题和纯文本 | `requests` 下载 HTML，标准库 `HTMLParser` 抽取正文，去掉 script/style，按 `max_chars` 截断 |

第二个能力选的是 **`read_page`（网页正文读取）**：搜索只给摘要，要回答细节问题或验证信息，需要把搜索到的链接打开读正文；两个工具串起来就是「先搜后读」的完整链路。

整个目录完全自包含：只依赖 `anthropic` 和 `requests` 两个第三方库，不引用 `homework/` 之外的任何代码或文件。

## 目录结构

```
homework/
├── agent/
│   ├── config.py      # 模型名、步数、超时等默认配置（读环境变量）
│   ├── llm.py         # 创建 Anthropic 客户端
│   ├── web.py         # web_search / read_page 的抓取与解析实现
│   ├── tools.py       # 两个工具给模型的 schema + 统一分发 dispatch()
│   ├── loop.py        # ReAct 循环 run_agent()，记录 Step / Trajectory
│   └── __main__.py    # 命令行入口 python -m agent "问题"
├── tests/
│   └── test_tools.py  # 离线单元测试（不联网、不调模型）
├── eval/
│   ├── cases.json     # 4 条评测用例（搜索 / 读页 / 混合）
│   └── run_eval.py    # 用 Claude Sonnet 跑评测，结果存 outputs/
├── outputs/           # 评测结果 JSON
├── requirements.txt
└── README.md
```

## 运行

```bash
pip install -r requirements.txt

# 需要提供 Anthropic API 凭证（二选一）
export ANTHROPIC_API_KEY=sk-ant-...
# 或 export ANTHROPIC_AUTH_TOKEN=...
# 如果走代理网关，再设置 export ANTHROPIC_BASE_URL=https://...

# 1) 提问
python -m agent "2024 年夏季奥运会在哪个城市举办？"
python -m agent "读取 https://example.com/ 的标题" --json

# 2) 离线单元测试（11 条）
python -m unittest discover -s tests -v

# 3) 模型评测（4 条用例，默认 claude-sonnet-5-5）
python eval/run_eval.py
```

环境变量：

| 变量 | 说明 |
| --- | --- |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` | 必填，API 凭证 |
| `ANTHROPIC_BASE_URL` | 可选，自定义网关地址 |
| `HOMEWORK_MODEL` | 可选，默认 `claude-sonnet-5-5`（Claude Sonnet） |

## 工作流程

`run_agent(question)`：

1. 把问题和系统提示发给 `claude-sonnet-5-5`，并附上 `web_search`、`read_page` 两个工具定义。
2. 模型返回 `stop_reason == "tool_use"` 时，取出 `tool_use` 块，交给 `tools.dispatch()` 执行，把结果作为 `tool_result` 回填给模型，继续下一轮。
3. 模型不再调工具（`end_turn`）时，输出最终答案；如果达到 `max_steps`（默认 8）轮仍没结束，就不带工具再问一次，让模型基于已有信息总结。
4. 每一轮工具调用记录为 `Step(tool, args, observation, ok, latency_ms)`，整次问答记录为 `Trajectory`。

工具执行失败（网络错误、非法 URL、未知工具名等）不会抛出异常，而是返回 `ok=False` 的文本，让模型知道失败原因并自行调整。

## 实测结果

运行环境：conda 环境 `dl`，Python 3.x，`anthropic 2.17.0`。

**单元测试**：11/11 通过（`tests/test_tools.py`）。

**模型评测**（`python eval/run_eval.py`，模型 `claude-sonnet-5-5`，结果见 `outputs/eval_20261219_185552.json`）：4/4 通过。

| 用例 | 问题 | 要求调用 | 实际调用 | 结果 |
| --- | --- | --- | --- | --- |
| W1 | 2024 年夏季奥运会在哪个城市举办？ | web_search | web_search, read_page | PASS |
| W2 | Python 的创建者是谁？ | web_search | web_search, read_page | PASS |
| R1 | 读取 https://example.com/ 的标题 | read_page | read_page | PASS |
| M1 | 先搜索 Python 官网，再读取首页标题 | web_search + read_page | web_search, read_page | PASS |

说明：`web_search` 通过解析 Bing 搜索结果页实现，Bing 偶尔会对某些查询返回不相关的条目（W1 运行时模型也遇到了并如实说明了这一点），模型仍结合其他搜索结果给出了正确答案。评测判定标准是「最终答案包含任一预期关键词」且「要求的工具都被调用过」。
