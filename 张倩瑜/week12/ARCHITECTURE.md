# ARCHITECTURE — 多国 AI 新闻调研多智能体技术方案

本项目基于第 12 讲「开源 Harness 对比」中的 LangGraph `StateGraph` 参考工程演化而来，核心升级是将静态的「两路固定检索」扩展为**基于 LangGraph `Send` API 的动态多国派生 Subagent（Fan-Out / Fan-In）架构**，并默认全链路接入 DeepSeek API。

## 1. 核心架构图

```
                        ┌── Send("country_subagent", SubagentState[中国]) ───────┐
                        ├── Send("country_subagent", SubagentState[美国]) ───────┤
                        ├── Send("country_subagent", SubagentState[俄罗斯]) ─────┤
                        ├── Send("country_subagent", SubagentState[日本]) ───────┤
                        ├── Send("country_subagent", SubagentState[英国]) ───────┤
START ──▶ planner ──────┼── Send("country_subagent", SubagentState[法国]) ───────┼──▶ aggregator ──▶ reviewer ──(通过/达上限)──▶ END
     (主Agent·规划派发)  ├── Send("country_subagent", SubagentState[奥地利]) ─────┤  (主Agent·跨国汇总       │
                        ├── Send("country_subagent", SubagentState[肯尼亚]) ─────┤   与横向对比)            │ (不通过，退回重写
                        ├── Send("country_subagent", SubagentState[印度]) ───────┤       ▲                  │  MAX_LOOPS = 2)
                        ├── Send("country_subagent", SubagentState[土耳其]) ─────┤       └──────────────────┘
                        ├── Send("country_subagent", SubagentState[印度尼西亚]) ─┤
                        └── Send("country_subagent", SubagentState[阿联酋]) ─────┘
```

## 2. 如何实现「派生 Subagent 互不影响」

1. **状态隔离（State Isolation）**：
   - `MainState` 与 `SubagentState` 严格分离（`multi_agent/state.py`）。
   - `dispatch_subagents` 通过 `Send("country_subagent", {...})` 给每个国家只传递该国的 `country`、`focus_keys`、`question`、`task_brief`，不传递全局 `subagent_reports` 或其他国家的中间数据。
   - 各国 Subagent 既看不到兄弟 Subagent 的检索内容，也无法修改其他国家的状态。
2. **上下文隔离（Context Compression）**：
   - 每个 Subagent 并发检索本国四个维度的新闻。Google News、Bing 和自定义补充查询都受本国媒体域名清单与本地语种限制。RSS 原文标题、采用的摘要经 Lingua 识别后才参与排序和去重，无法确认时不收录。
   - 每条候选新闻按国家编码分配编号。DeepSeek 返回中文结论和编号，程序只接受本国、本维度的已知编号，从原始条目回填出处，缺少可用证据的维度标记为 `gap`。
   - 只将提炼后的结构化报告通过 `Annotated[list[dict], operator.add]` 归并到 `MainState["subagent_reports"]`，避免把 12 个国家的原始 XML/长文本直接塞爆主 Agent 的上下文窗口。
3. **故障隔离（Fault Isolation）**：
   - `country_subagent` 完整包裹在单国 `try/except` 中：即便某国网络波动或单次 API 异常，也只会返回该国 `status="error"` 的占位报告，其余 11 个国家照常完成并由主 Agent 正常汇总，且在报告中如实注明该国缺口。

## 3. 主 Agent 汇总对比与审查闭环

- **主 Agent 规划（`planner`）**：识别目标国家（默认全部 12 国，也可由问题或参数限定子集）和核心焦点维度（默认全部 4 维），调用 DeepSeek API 生成统一派发任务；若用户仅点名名单外国家，直接走超范围短路拒答。
- **主 Agent 汇总对比（`aggregator`）**：等各国报告汇合后，DeepSeek 按摘要和维度返回中文比较及引用编号。代码校验编号、维度和点名国家后生成 Markdown，对比表和缺口由各国实际结果生成。没有有效引用的分析不发布，若分析全部无效则交给审查节点要求重写。
- **确定性规则审查（`reviewer`）**：不靠模型自觉，用 4 条确定性规则核验成稿：
  1. 已成功回传报告的国家必须全部覆盖；
  2. 本次请求的 4 个核心关注维度必须全部覆盖；
  3. 每一条 `- ` 结论行必须包含「来源」标注；
  4. 多国报告必须包含跨国对比表格或对比章节。
  - 未通过则退回 `aggregator` 附带 `review.issues` 重写，最多退回 `MAX_LOOPS = 2` 次。

## 4. 默认 DeepSeek API 配置

所有 Agent（`main:planner`、`subagent:<国家>`、`main:aggregator`）均通过 `common/llm_client.py` 统一调用 DeepSeek API：
- `DEEPSEEK_API_KEY`（或 `LLM_API_KEY`）：支持环境变量或 `week12/.env`
- `LLM_BASE_URL`：默认 `https://api.deepseek.com`
- `LLM_MODEL`：默认 `deepseek-v4-flash`（可随时覆写为 `deepseek-chat` 等 DeepSeek 模型）
- 每次调用的 `prompt / completion` token 均记录在 `MainState["token_usage"]` 中，落盘到 `outputs/logs/team_run.json` 并在网页端实时展示。
