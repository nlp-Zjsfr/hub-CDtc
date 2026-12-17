# 联网调研 Agent

> 一个会用搜索引擎的 Agent：**给定一个问题 → 先搜 → 再读正文 → 必要时算一下 → 带来源地回答**。

本目录是一个可独立运行的最小 Agent 工程，核心能力是**联网搜索**，另配了三件「调研必备」的辅助能力。
三种工具接入方式（Function Call / CLI / MCP）共用同一套工具与同一个 ReAct 循环。

---

## 它解决什么问题

大模型的知识停留在训练时刻，问它「最新消息 / 今天的天气 / 某个版本号 / 一条新闻的原话」，
它要么答错、要么一本正经地编。这个 Agent 的做法很朴素：

1. **不靠记忆，靠工具**。需要事实就先 `web_search`；
2. **摘要不够就读正文**。搜索结果只给标题+摘要，具体数字用 `fetch_page` 进页面里拿；
3. **数字交给工具算**。`calculate` 保证结果可复现，不靠模型心算；
4. **一切都给来源**。回答里必须带「标题 + URL」，查不到就直说查不到。

---

## 快速开始

### 1. 环境

用上层的虚拟环境（`../.venv`），依赖已经装好；需要重装时：

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 配置模型（只认环境变量，代码里不写任何 key）

```powershell
$env:LLM_API_KEY  = "sk-xxxx"                     # 必填；也接受 DEEPSEEK_API_KEY
$env:LLM_BASE_URL = "https://api.deepseek.com"    # 默认值，可省略
$env:LLM_MODEL    = "deepseek-chat"               # 默认值，可省略
```

任意 OpenAI 兼容服务都行（含本地 vLLM），只改这两个变量即可。
个别网关要额外请求头时用 JSON 传：`$env:LLM_EXTRA_HEADERS = '{"X-Key":"..."}'`。

### 3. 跑一次

```powershell
..\.venv\Scripts\python.exe main.py "DeepSeek 最近发布了什么模型"
..\.venv\Scripts\python.exe main.py "上海今天天气怎么样" --mode cli
..\.venv\Scripts\python.exe main.py "帮我算 1234 比 987 增长了多少百分比" --mode mcp
```

### 4. 离线模式（不联网也能演示流程）

```powershell
..\.venv\Scripts\python.exe main.py "DeepSeek 最近发布了什么模型" --mock
```

`--mock` 让工具回放 `tools/fixtures.json` 里**录制的真实响应**，不发起网页请求
（模型调用仍需联网）。样例来自 `python tools/record_fixtures.py`，可随时重录。

### 5. Web 演示台（图形化，看得到每一步）

```powershell
..\.venv\Scripts\python.exe -m uvicorn service.app:app --host 127.0.0.1 --port 8000
```

然后浏览器打开 <http://127.0.0.1:8000>。

页面把 ReAct 轨迹**边跑边推**（SSE，不是转圈等一个 JSON）：每一步展开
「模型思考 → 调用了什么工具 / 什么参数 → 拿回了什么观察」，失败步骤标红并给出
失败类型；右侧列出四个工具与它们的参数，可在页面上切换模式、改步数、开离线样例。

---

## 四个工具

| 工具 | 覆盖的问题 | 明确「不用于」 |
|---|---|---|
| `web_search` | 联网找「有哪些来源」（入口） | 已知具体链接要看正文 → `fetch_page`；今天几号 → `get_current_time` |
| `fetch_page` | 打开某个链接读正文（下一跳） | 还不知道看哪个站 → 先 `web_search` |
| `get_current_time` | 把「今天/最近/今年」钉成具体日期 | 查历史事件时间 → `web_search` |
| `calculate` | 把算式交给工具算，别让模型心算 | 符号推导、非数值问题 |

> 每个工具的 description 都点名了「什么时候别用我、去用哪个」——
> 这是**给模型看的路由信号**，比能力罗列更能减少选错工具。

`web_search` 内部是**多引擎降级**：`tavily`（有 key 时）→ `bing` → `duckduckgo`，
谁先给出结果就用谁，并把「本次用了哪个引擎」返回，方便定位问题。

---

## 三种工具接入方式

同一套工具、同一个循环，只是「工具怎么接进来」不同：

| 模式 | 怎么接 | 特点 |
|---|---|---|
| `function_call` | 把 schema 交给模型，模型返回结构化 tool_calls | 路径最短；参数受 schema 约束 |
| `cli` | 只给一个 `run_cli(command)`，模型自己拼命令行 | schema 帮不上忙；靠**子命令白名单**守安全边界 |
| `mcp` | 工具由独立进程经 MCP 协议声明 | 工具与 Agent 解耦；返回只能走文本，需自己打包失败态 |

```powershell
..\.venv\Scripts\python.exe main.py "..." --mode function_call   # 默认
..\.venv\Scripts\python.exe main.py "..." --mode cli
..\.venv\Scripts\python.exe main.py "..." --mode mcp
```

命令行工具也能**脱离 Agent 单独用**（调试工具时先手敲一遍）：

```powershell
..\.venv\Scripts\python.exe modes\cli\toolcli.py search --q "DeepSeek V4"
..\.venv\Scripts\python.exe modes\cli\toolcli.py fetch  --url https://example.com
..\.venv\Scripts\python.exe modes\cli\toolcli.py calc   --expr "(1234-987)/987*100"
```

---

## 目录

```
作业/
├── main.py                      # 命令行入口（三种接法 + 离线开关）
├── requirements.txt
├── README.md
├── common/
│   ├── llm_client.py            # 统一 OpenAI 兼容客户端，配置全走环境变量
│   └── trajectory.py            # 轨迹数据结构（三种接法共用）
├── harness/
│   └── agent.py                 # ReAct 主循环（与工具接入方式解耦）
├── tools/
│   ├── registry.py              # 工具注册表：schema + 实现 + dispatch（唯一出处）
│   ├── web_search.py            # web_search：多引擎降级（tavily / bing / duckduckgo）
│   ├── web_page.py              # fetch_page：抓网页正文
│   ├── misc.py                  # get_current_time / calculate
│   ├── html_text.py             # HTML → 纯文本（标准库手写，不依赖 bs4）
│   ├── net.py                   # HTTP 公共层：超时 / 重试 / 编码修复 / 失败归一
│   ├── mock_store.py            # 离线样例回放
│   ├── fixtures.json            # 录制好的真实响应
│   └── record_fixtures.py       # 联网录制样例
├── modes/
│   ├── function_call/runner.py
│   ├── cli/{runner.py,toolcli.py}
│   └── mcp/{server.py,runner.py}
└── service/                     # Web 演示台（可选）
    ├── app.py                   # FastAPI：SSE 实时推送轨迹 + 工具试跑接口
    └── static/index.html        # 单文件前端：时间线可视化 + 模式切换
```

---

## 几个刻意的设计

- **失败只有三种**：`exec_error` / `empty` / `timeout`。定成有限枚举，
  评测与前端才能稳定统计；`empty`（查不到）与 `exec_error`（工具坏了）分开措辞，
  模型才知道前者该如实说没有、后者可以换路重试。
- **dispatch 永不抛异常**：任何工具失败都变成结构化结果回填给模型，
  让它有机会「失败了 → 换个关键词再来」，而不是把整条循环打断。
- **编码修复放在 HTTP 层**：很多网页不声明 charset，`requests` 会按 ISO-8859-1 解码，
  于是「搜索能搜到、抓正文全是乱码」。这一处修好，所有抓页工具都受益。
- **步数耗尽也要收尾**：循环里最后再给模型一次「只准说话、不准调工具」的机会，
  把已查到的整理成答案，而不是直接掐断输出一句「已达到最大步数」。

---

## 已知限制

- **不渲染 JS**：`fetch_page` 只取服务端返回的 HTML，纯前端渲染的站点会拿到空正文，
  此时如实报「该来源不可用」，不猜内容。
- **免费搜索页会变**：Bing / DuckDuckGo 的 HTML 结构随时可能调整，解析随之失效；
  结构变了换引擎或改解析即可（引擎是三选一的插槽）。
- **国内可达性**：`duckduckgo` 在国内多数网络不可达（会超时），属于预期内的兜底项；
  `bing` 通常可用。要更稳就配 `TAVILY_API_KEY`，它会自动提到最优先。
- **`calculate` 是白名单求值**：只支持四则、幂与少量数学函数，**不是** `eval`，
  传进来的任何代码都不会被执行。
