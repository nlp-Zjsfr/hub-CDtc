# 第十二周作业：给 Harness 加上「派发子代理」

在第十周的联网搜索 Agent 上增加子代理。没有使用任何现成的 Agent 框架或第三方 Harness 代劳。

## 四条要求分别在哪

| 要求 | 实现 | 位置 | 自检 |
|---|---|---|---|
| 子代理做成一个工具，内部是独立的 Agent 循环 | `spawn_agent`；每个子代理新建一个 `ReActAgent`，和主代理是同一个类 | `harness/subagents.py` `spawn` / `_run` | [1] |
| 最后的结果作为工具结果返回主代理 | `wait_agent` 返回结论；只回结论，不回过程 | `wait` / `_report` | [3] |
| 子代理运行时不阻塞主代理 | 每个子代理一个线程，`spawn_agent` 立刻返回编号 | `spawn` | [2]、[6] |
| 只允许一层 | 子代理的工具箱里根本没有派发类工具 | `SubAgentManager.__init__` | [1] |

## 运行

```bash
python selfcheck.py          # 离线自检，29 项，不需要 Key
python demo.py               # 离线演示（假模型 + 假搜索），看并行时间线

pip install -r requirements.txt
set LLM_API_KEY=你的Key       # PowerShell: $env:LLM_API_KEY="你的Key"
python main.py "分别查北京、上海、广州最近三天的新闻，各总结三条"
```

可选环境变量：`LLM_BASE_URL`（默认 DeepSeek）、`LLM_MODEL`（默认 `deepseek-chat`）、`TAVILY_API_KEY`。

## 结构

```
主代理 ReActAgent(main)
  工具：web_search / fetch_page / get_current_time / calculate
        spawn_agent / wait_agent / list_agents / cancel_agent
  收件箱：SubAgentManager
            ├─ 线程1 → ReActAgent(sub-1)  工具：只有上面第一行的 4 个
            ├─ 线程2 → ReActAgent(sub-2)
            └─ 线程3 → ReActAgent(sub-3)
```

| 文件 | 内容 |
|---|---|
| `harness/agent.py` | ReAct 循环（主、子共用） |
| `harness/subagents.py` | 子代理管理器和四个工具 |
| `harness/toolbox.py` | 工具登记与分发，永不抛异常 |
| `harness/llm.py` | OpenAI 兼容接口 |
| `tools/` | 搜索、读网页、时间、计算（沿用第十周） |

## 设计上的取舍

- **子代理从空白上下文开始**，只拿到任务描述。所以 `spawn_agent` 的工具描述里写明「看不到当前对话，要写全」。
- **只回结论**。搜索到的原始材料留在子代理自己的对话里，主对话不会被撑大；完整过程存到 `outputs/<时间>/sub-N.json`，方便回看。结论超过 4000 字时保留头尾。
- **结果不会丢**。做完的结论会在主代理下一次问模型前自动送达；模型想收尾而还有子代理没交差时，循环先等它们，再让模型回答一轮。
- **有上限**：同时最多 4 个、总共最多 8 个，子代理最多 6 次工具调用，单次最长等 180 秒。
- **停主必停子**：主代理结束或出错时取消所有子代理。
- **重复调用拦截对 `wait_agent`、`list_agents` 例外**，否则正常的「再查一次状态」会被当成原地打转。

## 局限

- 取消是「协作式」的：只在两步之间检查标记，正在进行中的模型请求或网页请求要等它自己返回或超时。
- 子代理之间不能通信，也不共享记忆。
- 子代理和主代理权限相同（这里只有只读工具）。如果以后加写文件、执行命令，需要给子代理单独收紧，并考虑 worktree 之类的隔离。
- 离线自检和演示用的是按剧本回复的假模型，证明的是 Harness 行为；真实模型会不会合理地派子代理，需要配 Key 实际跑。
