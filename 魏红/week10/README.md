# Week10 作业：能联网搜索的 Agent

## 做了什么
自己从零写了一个最小的 ReAct Agent（不依赖课程的 harness），工具层有四个工具：

| 工具 | 作用 |
|---|---|
| `web_search(query, limit)` | 联网搜索，返回标题/链接/摘要。后端链：有 `TAVILY_API_KEY` 用 Tavily；否则 Bing（cn.bing.com）→ DuckDuckGo，前一个失败或无结果自动换下一个，无需 Key |
| `fetch_page(url)` | 读网页正文前几千字，用于核对数字和日期 |
| `get_current_time()` | 模型不知道今天几号，"最近/今天"先取日期再搜 |
| `calculate(expression)` | AST 白名单计算器，不用 eval |

本地 RAG/图查询工具按老师说的"可要可不要"，没接。

## 文件
- `agent.py`：ReAct 循环。没有工具调用即最终答案；步数上限；同一调用重复 3 次被拦；步数耗尽后不带工具强制收尾。
- `tools/web_search.py`、`tools/basic.py`、`tools/registry.py`：工具、schema、`dispatch`（永不抛异常，失败变成"错误类型 + 下一步怎么办"）。
- `selfcheck.py`：13 项自检。

## 设计要点
- 工具描述写了"什么时候用"：多跳问题一次搜一条边；摘要不够用 fetch_page 核对。
- 区分"搜不到"（无结果，叫模型换词、别编）和"接口坏了"（所有后端报错）。
- 黑名单：`SEARCH_BLOCK_DOMAINS` 过滤不可信来源。
- 系统提示注入今天日期，回答要求列来源 URL。

## 运行
```powershell
pip install -r requirements.txt
python selfcheck.py                       # 不需要 LLM Key，但搜索那一项会真联网
$env:LLM_API_KEY = "sk-..."               # OpenAI 兼容接口；可选 LLM_BASE_URL / LLM_MODEL
python agent.py "最近两三天 OpenAI 发布了什么？"
python agent.py "DeepSeek 母公司的创始人还创办过哪家公司？"      # 多跳
```

## 验证情况
- **已验证**：`selfcheck.py` 13 项全过——计算器（含注入拦截）、参数错误、未知工具、真实联网搜索（今天实测 Bing 返回当天新闻，DuckDuckGo 此时返回验证页，所以后备链是必要的）、用假模型驱动真实循环（时间 → 搜索 → 用搜索结果的 URL 读原文 → 计算）、重复调用拦截、步数耗尽强制收尾。
- **没验证**：**接真实大模型的端到端问答**——本机没有配置 LLM Key，所以"问最近两三天的事""多跳多次搜索"这两个老师要求的验证场景，我只验证了搜索工具能拿到最新内容和循环机制，没有看到真实模型的回答。你配上 Key 后跑上面两条命令即可，建议把输出保存成作业证据。Tavily 后端同样没试（没有 Key）。
- 搜索摘要来自网页抓取，Bing 页面结构变了正则会失效；这是无 Key 方案的代价。
