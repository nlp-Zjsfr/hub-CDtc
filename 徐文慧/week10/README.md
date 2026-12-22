# 联网搜索 Agent 作业

> 模型负责决定「要不要搜、搜什么、要不要打开链接、要不要换算」；  
> **网页结果来自 DeepSeek Search/Fetch API**，单位换算由本地 `unit_convert` 完成。

## 工具一览

| 工具 | 作用 | 后端 |
|---|---|---|
| `web_search` | 联网搜索（必选） | `POST /v1/tools/search` |
| `fetch_url` | 抓取指定网页正文（自选） | `POST /v1/tools/fetch` |
| `unit_convert` | 长度/质量/温度换算（自选） | 本地计算，不联网 |

循环：Function Call → 执行工具 → 观察回填 → 再问。

## 怎么跑

```powershell
cd week10-RAG与图谱\homework_web_agent
pip install -r requirements.txt

# 1. 不花搜索额度：先验证单位换算与路由
python demo.py --selftest

# 2. 配 Key（不要写进代码）
$env:LLM_API_KEY  = "sk-xxxxxxxx"
$env:LLM_BASE_URL = "https://api.deepseek.com"   # 可省略
$env:LLM_MODEL    = "deepseek-flash"             # 可省略

# 3. 真打一枪搜索 API
python demo.py --selftest --live-search

# 4. 完整 Agent
python demo.py "DeepSeek 最近开放了哪些应用 API？"
python demo.py "100 英里等于多少公里？"

# 5. 对照：不给工具
python demo.py "今天有什么 AI 新闻？" --no-tools
```

## 公司代理（常见 407）

本机若已设 `HTTP_PROXY` 但未带账号，会报 **407 Proxy Authentication Required**。

```powershell
# 方案 A：代理里带账号密码（只放环境变量，勿写进仓库）
$env:HTTP_PROXY  = "http://USER:PASS@proxy-host:8080"
$env:HTTPS_PROXY = $env:HTTP_PROXY

# 方案 B：手机热点 / 能直连外网时，清掉代理
Remove-Item Env:HTTP_PROXY, Env:HTTPS_PROXY, Env:http_proxy, Env:https_proxy -ErrorAction SilentlyContinue
```

Key 注意：**只有一个 `sk-` 前缀**。账号、密码、API Key 一律走环境变量，不要写进代码。

## 设计要点

1. **用独立 Search API，而不是对话里的 `deepseek_web_search`**  
   后者由服务端自动搜，Agent 看不到「调了什么工具」；作业要展示的是 Function Call 轨迹。
2. **工具返回即提示词**：成功写清标题/链接/摘要或换算结果；失败写原因，并明确「不要编造」。
3. **Key 只走环境变量**，与课程其他周一致。
4. **`ori_question`**：Agent 调 `web_search` 时若模型未传，循环会自动塞入用户原问题，利于意图理解。

## 文件

```
homework_web_agent/
├── search_tool.py    # web_search / fetch_url
├── unit_tool.py      # unit_convert
├── registry.py       # schema + dispatch
├── llm_client.py     # OpenAI 兼容客户端
├── agent.py          # ReAct / Function Call 循环
├── demo.py           # 入口
└── requirements.txt
```

## 参考

- [网页搜索与抓取](https://api-docs.deepseek.com/zh-cn/guides/search/)
