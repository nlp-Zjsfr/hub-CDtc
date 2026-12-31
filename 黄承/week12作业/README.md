# Week 12 作业：在 harness 里派发 subagent

目标：把 week11 的 ReAct harness 往前推一步——让**主 agent 派发 subagent**，
一个研究主管带着一支「分析师团队」做投研综述。

关键点：**派发不需要改主循环**。主循环照旧只认 ToolProvider 的 `openai_tools()`
与 `call()` 两个方法；「派发」只是**换了一个 Provider**（`DispatchProvider`），
它把 `dispatch_subagent` 当成又一个工具挂上去，内部递归再跑一遍同一个循环。

改自 `week11作业` 的 harness（`harness/react.py`、`harness/context.py`、
`common/llm_client.py`、`common/trajectory.py` 都源自那里），按本作业换域为「投研分析团队」。

## 场景

主 agent 是**券商研究所的研究主管**，可以把互不依赖的调研并行派给团队里的分析师：

| subagent | 面向 | 可用工具（最小权限） | 何时派 |
| --- | --- | --- | --- |
| `market-analyst` | 行情面 | `get_stock_quote` / `get_stock_kline` | 问「最近价格怎么走、区间涨跌、波动」 |
| `fundamentals-analyst` | 基本面 | `get_fundamentals` / `search_filings` | 问盈利质量、估值、经营与风险原文 |
| `news-analyst` | 消息面 | `search_news` | 问近期催化、有没有负面事件 |
| `risk-analyst` | 风险 / 唱反调 | `search_filings` / `search_news` / `get_fundamentals` | 主动找反面证据、检验乐观判断 |

## 快速开始

在 `week12作业` 目录打开 PowerShell，Python 3.11+：

```powershell
python -m pip install -r requirements.txt
$env:LLM_API_KEY = $env:DEEPSEEK_API_KEY      # 或直接设置 LLM_API_KEY
python research.py --verbose                  # 用示例问题跑一遍，打印派发与嵌套过程
python research.py --question "评估宁德时代值不值得关注" --verbose
```

模型与网关全部走环境变量（见 `common/llm_client.py`）：`LLM_API_KEY` / `LLM_BASE_URL` /
`LLM_MODEL`（默认 `deepseek-chat`）。任何 OpenAI 兼容网关都能直接换。

常用参数：`--question`（研究问题）、`--max-steps`（主 agent 最多工具步数，默认 6）、
`--sub-budget`（每个 subagent 独立窗口的 token 预算，默认 32000）、
`--output`（会话记录路径）、`--verbose`（打印每一步与嵌套的 subagent 过程）。

## Web 运行面板（实时看派发）

除命令行外，还有一个单文件前端 + 本地服务，把「派发」这件事**实时**画出来：

```powershell
python server.py --open          # 启动后自动打开 http://127.0.0.1:8000
```

页面左侧是研究问题输入框与分析师大名单；右侧看板随任务推进实时生长：主 agent 的每一步、
每个被派发 subagent 的**独立泳道**（自己的工具调用与结论）、以及最后由研究主管汇总的综述。
前端是单个 `web/index.html`（零依赖、样式内联），服务 `server.py` 也只用标准库。

链路：`server.py` 用一个工作线程跑 `research.run()`，`emit` 回调把事件塞进线程安全的 queue，
请求线程再把它们写成 **SSE**（`/api/research?question=...`）推给前端。CLI 与 Web 共用
`research.run()` 这一处编排——`research.py` 只是把 `emit` 换成打印器。不接模型的自测见下。

## 派发是怎么实现的

一句话：**派发 = 又一个 ToolProvider**。三层结构：

```
主 agent ──(dispatch_subagent 工具)──> DispatchProvider
                                          │  解析 brief、限定工具、装新窗口
                                          ▼
                                     ScopedProvider（只给该 subagent 允许的工具）
                                          │
                                          ▼
                                    run_agent(...)  ← 同一个循环，递归跑一遍
```

四个关键设计（`agents/dispatch.py` 顶部有完整注释）：

1. **递归复用同一个循环**。子 agent 不是另写一套 agent，而是把 `run_agent` 再跑一遍，
   只换了 system、换了一份**全新的 ContextManager**、换了受限的工具集。
2. **上下文隔离**（本讲的卖点）。子 agent 的历史 = [它自己的 system] + [主 agent 给的 brief]
   + [它自己的工具往返]。主 agent 的历史一丁点都不流进去；反过来，子 agent 翻了多长的
   中间结果，也只把**最终结论**回灌。于是「查了 8 页年报」在主 agent 窗口里只占一行结论。
3. **最小权限**。每个 subagent 的 `.md` frontmatter 里写死 `tools`；`ScopedProvider`
   据此过滤 schema 并在执行前再拦一道。行情分析师拿不到 `get_fundamentals`，就不会越界谈基本面。
4. **深度限制**。默认只允许派发一层（`max_depth=1`）：subagent 用的 `ScopedProvider`
   根本不暴露 `dispatch_subagent`，天然不会再往下派，防止无限递归。

### harness 相对 week11 的两处改动

`harness/react.py` 为「并行派发」改了两点，其余照旧：

- **同一轮的多个工具调用并发执行**（`asyncio.gather`）。week11 是 `for tc in tool_calls`
  一个接一个；串行会把「并行派发多个 subagent」的总耗时变成求和。
- **模型调用走 `asyncio.to_thread`**。`llm_client.chat` 是同步阻塞调用，直接 await 会卡住
  事件循环，上面那个 gather 就退化成串行；放进线程里，多个 subagent 的模型调用才能真正并发。

## 分工表

| 层 | 谁负责 | 放在哪 |
| --- | --- | --- |
| 主 agent 的做事原则 | 编排入口 | `research.py` 的 `SYSTEM` |
| 每个 subagent 的角色与口径 | subagent 定义 | `.trae/agents/<名字>.md` 正文 |
| 发现 subagent、把索引常驻进 system | 注册表 | `agents/registry.py` |
| 把「派发」包成又一个 Provider | 派发层 | `agents/dispatch.py` |
| 取数工具（行情 / 财务 / 新闻 / 年报） | 工具 | `tools/registry.py` |
| 离线示例数据 | 数据 | `data/research_data.json` |
| 问模型 → 执行工具 → 回填 → 再问 | harness | `harness/react.py` |
| 每轮放什么进窗口 | harness | `harness/context.py` |

## 文件

```
week12作业/
├── .trae/agents/            # 4 个 subagent 定义（frontmatter：tools / max_steps）
│   ├── market-analyst.md
│   ├── fundamentals-analyst.md
│   ├── news-analyst.md
│   └── risk-analyst.md
├── research.py             # 编排入口（CLI）：可复用的 run() + 打印器
├── server.py               # 本地 SSE 服务（标准库）：跑 run() 并把事件推给前端
├── web/index.html          # 单文件前端：实时派发看板（零依赖）
├── harness/react.py        # ReAct 循环（并发执行同一轮多工具 + to_thread）
├── harness/context.py      # 上下文组装：预算 + none/truncate（每个 subagent 一份）
├── agents/registry.py      # subagent 发现、索引、按名字取正文
├── agents/dispatch.py      # 核心：DispatchProvider / ScopedProvider / dispatch_spec
├── common/llm_client.py    # OpenAI 兼容客户端（同步，由 harness 包进线程）
├── common/trajectory.py    # 轨迹结构（Step 增加 agent / sub，Trajectory 增加 subagents）
├── tools/registry.py       # 5 个取数工具（schema + 执行，不含派发）
├── tools/data_source.py    # 离线数据读取 + 简称/代码归一
├── data/research_data.json # 虚构示例数据（3 只标的）
├── test_pipeline.py        # 不花钱的自测：假模型驱动整条管线
└── requirements.txt
```

## 自测

```powershell
python -m unittest -v test_pipeline
```

10 项，全部用**无状态路由的假模型**驱动，不消耗真实调用：agents 索引是否拼进主 agent
system、`dispatch_spec` 是否枚举出全部分析师、`ScopedProvider` 是否过滤工具并拦截越权、
达到深度上限后是否派不动、未知 agent 是否报错、端到端能否**一轮并行派发两个分析师并汇总**、
子 agent 的上下文是否**隔离**（system 是它那份 `.md`、历史只有主 agent 给的 brief）、
离线取数（含简称归一与失败态）、`truncate` 压缩是否保住用户原话。

## 数据与边界

- `data/research_data.json` 是**虚构示例数据**（海康威视 002415 / 贵州茅台 600519 /
  宁德时代 300750），只为演示与自测可复现，不构成任何真实行情或财务信息。
- 用的是离线固定数据，不联网——本讲重点是「派发机制」而非数据获取。
- 系统提示里明确：**不做投资建议、不预测涨跌**，问到时直接说明超出能力边界；
  综述要区分事实与判断，并标明结论来自哪位分析师。
