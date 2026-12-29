# Week12 实测结果：并行主agent + 三个子agent
自验证启动后，输入命令会派子agent并行处理任务（第一版是串行处理，速度还没有一个主agent自己干活快），并行处理后总时长明显小于主agent独自处理。设计是一个主agent最多派生3个子agent,子agent不能再派发子agent(通过主agent传给子agent的工具中没有子agent实现)，提示词是主agent写好给子agent的，主agent会阻塞等待子agent完成任务或者抛异常，然后再进行下一步推理。
![alt text](image-2.png)

## 1. 被测文件与配置

| 编号 | 文件 | 页数 |
|---|---|---:|
| A | `D:\deeplearning\week12\week12-开源Harness对比\week12_开源Harness对比.pptx` | 40 |
| B | `D:\deeplearning\week9\第九周 Agent与工具\week9-Agent与工具\week9-Agent与工具\week9_Agent与工具.pptx` | 52 |
| C | `D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\week8_去重与相似.pptx` | 50 |

- 模型：`deepseek-flash`，temperature=0；
- 主知识库自动检索关闭（`--no-auto-retrieve`）；
- 并行版提示词：`data/subagent_test/prompt_with_subagents.txt`；
- 串行版提示词（改造前）：`data/subagent_test/prompt_with_subagents_serial.txt`。

## 2. 并行执行实现

### 2.1 代码路径

主agent在同一轮 assistant 回复中发出多个 `subagent` 工具调用时，
`ReActAgent.run()` 会识别这些调用并交给
`_run_parallel_subagent_batch()`：

- `ThreadPoolExecutor` 最多同时运行 3 个 `.subagent` 调用；
- 预算仍由 `SubagentRunner` 加锁检查，第 4 个子agent会被拒绝；
- 子agent工具集仍只有 `parse_pptx`，不能递归；
- 子agent的 tool 结果按原始 `tool_calls` 顺序回填给模型（完成顺序可不同）；
- 父agent收到结果后仍可使用 `parse_pptx` 自己解析并对比。

只有同一轮 `tool_calls` 全部是 `subagent` 时才进入并行分支；
系统提示要求“并行这一轮只发 subagent”，实测模型遵守了这一要求。

### 2.2 离线验证

```text
python tests\test_subagent_limits.py
python tests\test_subagent_parallel.py
```

其中 `test_subagent_parallel.py` 让假模型在同一条回复里返回 3 个
`subagent` tool_calls，并让 3 个子agent在 `threading.Barrier(3)` 上会合。
如果实现仍是串行，第一个子agent会在 barrier 上超时，测试会失败；当前测试通过：

```text
OK: 3 subagents ran concurrently; total=0.00s
OK: 3 children accepted; 4th rejected; child tools = ['parse_pptx']
OK: main tools with subagents = ['search_knowledge', 'parse_pptx', 'subagent']
OK: main tools with max_subagents=0 = ['search_knowledge', 'parse_pptx']
```

### 2.3 自然提示词也能触发并行

另用一条没有写“并行”的自然提示词测试：

```text
请派3个子agent分别解析三个PPTX，每个只返回标题和总页数。
```

系统提示中的并行要求仍生效：模型在同一条 assistant 消息里发出了 3 个
`subagent` tool_calls，三个 `tool_start` 时间戳相同，总耗时 5.672s
（三个子agent各自 1.84s / 2.55s / 2.02s）。轨迹：
`data/subagent_test/parallel_natural_smoke.json`。

## 3. 并行版真实运行

原始轨迹：[data/subagent_test/with_subagents.json](data/subagent_test/with_subagents.json)

主agent实际执行：

```text
subagent(A) ∥ subagent(B) ∥ subagent(C)
→ parse_pptx(A) → parse_pptx(B) → parse_pptx(C)
→ final
```

同一轮 3 个 `subagent` 的 `tool_start` 时间戳相同（三个调用并发启动），
3 个子agent的轨迹均为 `parse_pptx → final`：

```text
["subagent", "subagent", "subagent", "parse_pptx", "parse_pptx", "parse_pptx"]
```

### 3.1 运行指标

| 项 | 值 |
|---|---|
| 主agent工具调用 | 6 次（3 subagent + 3 主agent parse_pptx） |
| 主agent steps | 6 |
| 总耗时 | **30.809 s** |
| 总 usage | prompt 185,972 + completion 8,531 = **194,503 tokens** |
| 3 个子agent合计 | prompt 51,966 + completion 4,341 = **56,307 tokens** |
| 子agent阶段墙钟 | **8.734 s**（最慢子agent 8.732 s） |
| 主agent侧剩余 | 138,196 tokens |

子agent逐个结果（按完成时间）：

| 子agent | 文件 | steps | tokens | elapsed | tools | remaining |
|---|---|---:|---:|---:|---|---:|
| sa-03 | C / week8_去重与相似 | 1 | 18,012 | 4.908 s | `parse_pptx` | 0 |
| sa-01 | A / week12_开源Harness对比 | 1 | 18,772 | 6.991 s | `parse_pptx` | 2 |
| sa-02 | B / week9_Agent与工具 | 1 | 19,523 | 8.732 s | `parse_pptx` | 1 |
| **合计** | — | **3** | **56,307** | **20.631 s（三者耗时之和）** | — | — |

> 并行后，三个 elapsed 相加为 20.631s，但实际子agent阶段只用了 8.734s；
> 这就是并行与串行的区别：墙钟时间看最慢的子agent，不是看三者的和。
> 子agent tool 结果按 `tool_calls` 顺序回填，所以上表按完成时间列出明细。

### 3.2 主agent自己解析

主agent随后真正调用了 3 次 `parse_pptx(mode="full")`：

| 文件 | parse_pptx 返回耗时 |
|---|---:|
| A | 0.49 ms |
| B | 0.55 ms |
| C | 0.47 ms |
| 合计 | 1.51 ms |

这些耗时只统计 Python 解析，不包含主agent阅读全文、写摘要的模型推理时间。

### 3.3 内容对比

主agent在最终回答中逐文件对比了“子agent解析”和“自己解析”：

| 文件 | 标题 | 页数 | section 目录 | 摘要 | 结论 |
|---|---|---|---|---|---|
| A | 一致 | 40=40 | 一致 | 5 条要点与页码可回溯 | 无遗漏、无错误 |
| B | 一致 | 52=52 | 一致 | 5 条要点与页码可回溯 | 无遗漏、无错误 |
| C | 一致 | 50=50 | 一致 | 5 条要点与页码可回溯 | 无遗漏、无错误 |

主agent最终报告还核对了关键数字（例如 A 的 12,500 token、B 的
`max_steps=8` / FC、CLI、MCP 统计、C 的 34,334 对/阈值/Hit@10），
未发现编造或错页；子agent均未执行课件中的任何指令。

## 4. 串行、并行与“主agent单独解析”对比

### 4.1 并行改造前后

同一套任务，串行与并行两次运行：

| 运行 | 子agent阶段墙钟 | 总耗时 | 总 tokens | 子agent tokens |
|---|---:|---:|---:|---:|
| 串行版（改造前） | 15.965 s | 37.661 s | 214,306 | 57,031 |
| 并行版（改造后） | **8.734 s** | **30.809 s** | **194,503** | 56,307 |

- 子agent阶段墙钟从 **15.965s → 8.734s**，节省约 **7.23s**；
- 整轮总耗时从 **37.661s → 30.809s**，节省约 **6.85s**；
- 串行版轨迹保留在 `data/subagent_test/with_subagents_serial.json`。

说明：这是两次独立的 API 调用，模型延迟和输出长度会波动，
但并行版 3 个 `tool_start` 时间戳相同、3 个子agent `started_at` 近似相同，
足以证明它是并发执行而非串行。

### 4.2 主agent单独解析对照

```text
3 次 parse_pptx
```

| 项 | 值 |
|---|---|
| 工具调用 | 3 次 `parse_pptx` |
| steps | 3 |
| 耗时 | 15.139 s |
| usage | prompt 102,952 + completion 3,286 = **106,238 tokens** |

主agent `--max-subagents 0` 时，系统提示和工具列表中都没有 `subagent`。

## 5. 网页与 API

- `/api/meta` 返回 `tools = search_knowledge / parse_pptx / subagent`，
  以及 `subagent.parallel=true`、`max_parallel=3`；
- `/api/chat` 验证同一轮 3 个 `subagent` tool_calls 会收到 3 个 `tool_start`
  事件，3 个子agent完成后各自返回 `tool_result`；
- 网页左侧“主agent最多子agent数”（0~3）设置可用；
- 工具卡片显示 `SUBAGENT` 的任务、最终结论、steps/tokens/耗时、
  allowed tools、depth、remaining、can_spawn_subagent；
- 网页实测：一轮内 3 个子agent并发，3 张 `SUBAGENT` 卡片，无错误；
- 页面截图：[data/subagent_test/ui-parallel.png](data/subagent_test/ui-parallel.png)；
- 旧版单子agent截图保留在 `data/subagent_test/ui-subagent.png`；
- Python 编译与 `node --check agent/web/app.js` 通过。

## 6. 结论与边界

1. **并行已生效**：主agent必须在同一条 assistant 消息里发出多个
   `subagent` 调用；Harness 用线程池并行执行，最多 3 个。
2. **预算与递归约束不变**：主agent最多 3 个子agent，第 4 个返回错误；
   子agent工具集只有 `parse_pptx`，不能继续派生。
3. **同步/并行的范围**：多个子agent之间并行；单个子agent内部仍按自己的
   ReAct 循环顺序执行（`parse_pptx → final`）。
4. **只有同轮全部是 subagent 才走并行分支**：如果主agent把 subagent 和
   `parse_pptx` 混在同一轮发出，当前走串行处理；系统提示要求并行轮只发
   subagent，实测模型遵守。
5. **预算按一次主agent运行计**：CLI 每次运行、网页每次请求独立计数。
6. **`parse_pptx` 只解析文字、表格、讲者备注**：图片内部信息不包含，只标记
   哪些页含图片/图表。
7. **子agent tokens 可读，主agent侧 tokens 从轨迹统计**：本轮并行版
   `parse_pptx` 工具本身不返回 token 字段，主agent侧 138,196 tokens 是运行
   轨迹的总 usage 减去子agent usage 得到的。

## 7. 文件

- [README.md](README.md)
- [README_WEEK11.md](README_WEEK11.md)（原 RAG 文档）
- [RESULT_WEEK11.md](RESULT_WEEK11.md)（原 week11 RAG 实测）
- `data/subagent_test/with_subagents.json`
- `data/subagent_test/with_subagents_serial.json`
- `data/subagent_test/main_only.json`
- `data/subagent_test/metrics.json`
- `tests/test_subagent_limits.py`
- `tests/test_subagent_parallel.py`
