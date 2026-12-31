# week12 — 多国 AI 新闻调研多智能体（派生隔离 Subagent + 主 Agent 汇总对比）

按第 12 讲「开源 Harness 对比」的 LangGraph 多智能体架构改造：使用 LangGraph `StateGraph` + `Send` 动态派生 12 个**完全隔离、互不影响**的国家 Subagent，并行检索各目标国家最新的 AI 公开新闻，最后由**主 Agent** 汇合并生成跨国横向对比报告。

## 覆盖范围

- **12 个目标国家**：中国、美国、俄罗斯、日本、英国、法国、奥地利、肯尼亚、印度、土耳其、印度尼西亚、阿联酋
- **4 个核心维度**：
  1. **AI安全**：治理法规、安全评测、监管框架、风险与出口管制
  2. **AI国防应用**：军事智能化、自主/无人系统、国防采购与战略
  3. **AI民生就业**：就业冲击与岗位结构变化、技能再培训、教育与民生服务
  4. **AI建设**：智算中心、芯片/算力基础设施、能源保障与国家级 AI 投资
- **默认模型**：全部 Agent（主 Agent 规划、12 个国家 Subagent、主 Agent 汇总对比）**默认均调用 DeepSeek API**（`https://api.deepseek.com`，默认模型 `deepseek-v4-flash`，可通过 `LLM_MODEL` 环境变量覆写，如 `deepseek-chat`）。

## 新闻来源限制

每国只使用 `common/countries.py` 中列出的本国媒体及其子域名。Google News 和 Bing 只用于发现候选；程序从 Google RSS 的发布者网址或 Bing 原文网址核对域名，不能仅凭媒体名、国家后缀或搜索地区判定归属。

检索语言：中国中文，美国和英国英语，俄罗斯俄语，日本日语，法国法语，奥地利德语，肯尼亚斯瓦希里语和英语（均为官方语言），印度印地语，土耳其土耳其语，印度尼西亚印尼语，阿联酋阿拉伯语。

程序用 Lingua 在本地识别原文标题和采用的 Bing 摘要。Google 的聚合摘要可能混入其他媒体，故不采用。无法确认来源或语言时舍弃；没有合格条目时标注缺口，不用其他国家的新闻补齐。该检查针对 RSS 可见内容，不抓取全文，也不鉴别转载稿的最初作者。

DeepSeek 用中文分析，引用编号对应的媒体名、日期、域名和语种由代码回填。`citations` 保留原文标题和链接。`--offline` 仍联网并使用相同筛选规则，直接列出原文标题。已生成的历史报告不会自动重筛。

## 快速运行

在 `张倩瑜/week12` 目录下执行：

```powershell
pip install -r requirements.txt

# 1) 配置 DeepSeek API Key（二选一：环境变量或新建 week12/.env）
$env:DEEPSEEK_API_KEY = "sk-你的deepseek密钥"
# 可选：切换模型名
# $env:LLM_MODEL = "deepseek-chat"

# 2) 命令行直接运行（默认 live=True，全部 Agent 调用 DeepSeek API，全部 12 国并行派生）
python multi_agent/run_team.py

# 3) 只跑指定国家子集或自定义问题
python multi_agent/run_team.py --countries 中国,美国,阿联酋,肯尼亚
python multi_agent/run_team.py --question "重点对比美、英、法、奥在AI安全治理上的差异"

# 4) 启动可视化单文件网页：http://127.0.0.1:8000/team/
python serve.py

# 5) 无密钥离线冒烟测试（仍检索真实新闻，仅用确定性规则代替 LLM，且第 1 稿刻意演示审查退回重写）
python multi_agent/run_team.py --offline

# 6) 来源和语种回归测试（不联网，不调用真实模型）
python -m unittest discover -s tests -v
```

## 目录结构

```
week12/
├── common/
│   ├── paths.py            项目路径统一管理
│   ├── llm_client.py       DeepSeek / OpenAI 兼容客户端（支持 .env 与并发调用）
│   └── countries.py        12 国媒体域名清单、当地语言与四维检索词
├── tools/
│   ├── base.py             统一工具返回结构 {ok, content, error_type, latency_ms}
│   └── news_tools.py       Google News RSS + Bing News RSS 实时新闻检索工具（免搜索 Key）
├── multi_agent/
│   ├── state.py            MainState（主共享状态）与 SubagentState（私有隔离状态）
│   ├── subagent.py         独立派生国家 Subagent（上下文隔离 + 故障隔离 + 只回传结论与出处）
│   ├── nodes.py            主 Agent 节点：planner、dispatch_subagents(Send)、aggregator、reviewer
│   ├── graph.py            LangGraph StateGraph 编排 + MemorySaver + GRAPH_SPEC
│   ├── run_team.py         CLI 入口与示例问题（默认 live=True 调用 DeepSeek API）
│   └── page/index.html     单文件可视化演示页（无外部 CDN）
├── outputs/
│   ├── logs/team_run.json      最近一次完整运行轨迹与 Token 统计
│   └── reports/latest_report.md 最近一次主 Agent 跨国对比报告
├── serve.py                标准库 HTTP 服务（仅监听 127.0.0.1）
├── requirements.txt
├── README.md
└── ARCHITECTURE.md
```
