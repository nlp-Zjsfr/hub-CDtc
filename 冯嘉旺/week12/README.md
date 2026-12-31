# 多 Agent 投研 Harness

本项目在 Harness 中实现主 Agent 派发子 Agent。主 Agent 根据用户问题拆分任务，通过工具发起派发；子 Agent 分别使用独立的模型对话和工具额度调查新闻、风险，结果汇合后由主 Agent 输出带来源的简报。

## 工作流程

```text
用户问题 → 主 Agent
             │
             ├─ 派发新闻研究员 ─ 搜索 → 摘要和来源 ─┐
             └─ 派发风险研究员 ─ 搜索 → 摘要和来源 ─┤
                                                    ↓
                                      主 Agent 汇总 → 最终回答
```

1. 主 Agent 看到 `dispatch_subagents` 工具，由模型决定是否派发及任务内容。
2. Harness 验证任务，使用线程池并行运行子 Agent。每个子 Agent 只有自己的角色说明和子任务，没有主 Agent 的完整对话或其他子 Agent 的上下文。
3. 子 Agent 自主调用 `web_search`。Harness 执行搜索，将结果返回子 Agent；子 Agent 生成摘要后，将摘要、来源和状态返回主 Agent。
4. Harness 等待同一批子任务完成；单个失败会返回错误，不影响其他子任务结果。主 Agent 可以根据结果继续派发，最后汇总答案并注明不足。

本项目手写调度循环，没有使用 LangGraph。单次最多派发 4 个子 Agent，每批最多 2 个；每个子 Agent 最多进行 1 次实际搜索，防止无限调用。搜索结果是网页摘要，并不等于已核对全文。模型可能出错，重要信息应核查来源；子 Agent 和主 Agent 不提供投资建议。

## 文件

```text
week12/
├── harness.py       # 主 Agent、子 Agent、调度与工具调用
├── test_harness.py  # 不联网的流程测试
└── .env.example     # 密钥配置示例
```

课程资料 `code/` 和课件如果仍在目录中，它们是老师的示例，不参与本项目运行。

## 配置与运行

需要 Python 3.9 或以上，无需安装第三方 Python 包。将 `.env.example` 复制为 `.env`，填写 DeepSeek API Key：

```text
DEEPSEEK_API_KEY=你的密钥
```

程序读取 `week12/.env`，模型和搜索使用同一个密钥；不要提交 `.env`。如果已经配置过 `week11/.env`，可以在 PowerShell 中复制：

```powershell
Copy-Item -LiteralPath ..\week11\.env -Destination .env
```

在 `week12` 目录运行：

```powershell
python harness.py "请整理海康威视最近30天的公司新闻和相关风险，附上来源链接。"
```

也可以直接运行 `python harness.py` 进入交互模式，输入 `exit` 退出。每个问题独立处理。终端显示主 Agent 派发、子 Agent 搜索、结果返回和最终回答；并行任务的输出顺序可能不同。

## 测试与费用

```powershell
python -B -m unittest -v test_harness
```

测试使用模拟响应，不联网，验证并行、子 Agent 上下文隔离、结果回填、输入约束和单个子任务失败。还使用真实 API 验证了主 Agent 派发新闻与风险研究员并接收结果。

真实运行会调用 DeepSeek 模型和客户端 [Search API](https://api-docs.deepseek.com/zh-cn/guides/search/)，模型 Token 和成功搜索均可能产生费用，以官方最新价格为准。
