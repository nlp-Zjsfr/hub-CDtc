# USAGE_GUIDE.md — 代码调用与测试指南

> 所有命令都在 `code/` 目录下执行。
> 拿到包后**先跑 §2.4 的检索自测**：一条命令、几秒钟，能立刻确认环境是通的。

---

## 1. 环境准备

### 1.1 依赖

需要 **Python 3.10+**（代码里使用了 `X | None` 联合类型注解）。

```powershell
pip install -r requirements.txt
```

| 依赖 | 用途 | 不装的后果 |
|---|---|---|
| `faiss-cpu` | 向量索引（Flat / IVF / HNSW / PQ） | 建不了索引、检不了索 |
| `sentence-transformers` | 本地 embedding 推理 | 同上 |
| `jieba` / `rank-bm25` | 中文分词 + 关键词检索 | BM25 与混合模式不可用 |
| `pymupdf` / `pdfplumber` | PDF 文字层 / 表格层解析 | 无法重跑解析（不影响用现成数据） |
| `openai` | LLM 调用 | 生成层评测与 Agent 不可用 |
| `chromadb` | 只在 `bench_chroma.py` 里用 | 那个基准跑不了，其余不受影响 |
| `ragas` | 只在 `ragas_compare.py` 里用 | RAGAS 对照跑不了（不装不影响主流程） |

> `ragas` 没有写进 requirements（它会拖一堆 langchain 依赖）。要用时单独装：
> `pip install ragas langchain-openai langchain-huggingface`

### 1.2 配置模型（只认环境变量，代码里不写死）

```powershell
$env:LLM_API_KEY  = "sk-xxxx"                    # 必填；也接受 DEEPSEEK_API_KEY
$env:LLM_BASE_URL = "https://api.deepseek.com"   # 默认值，可省略
$env:LLM_MODEL    = "deepseek-v4-flash"          # 默认值，可省略
```

```powershell
# 某些网关需要额外的鉴权/路由头（JSON 形式传入，不要写进代码）
$env:LLM_EXTRA_HEADERS = '{"X-Key":"..."}'
# 推理模型先输出大段思考会拖慢演示；设为 1 关掉思考
$env:LLM_DISABLE_THINKING = "1"
```

```powershell
# web_search 调用 DeepSeek 官方 Search API，默认复用上面的 Key（或 DEEPSEEK_API_KEY）
$env:DEEPSEEK_SEARCH_BASE_URL = "https://api.deepseek.com"   # 默认值，可省略
$env:DEEPSEEK_SEARCH_TIMEOUT  = "20"                          # 默认值，可省略
```

> 搜索接口与 `LLM_BASE_URL` 分开配置：第三方 LLM 网关通常没有 `/v1/tools/search`，
> 所以 `web_search` 默认仍走 `https://api.deepseek.com`。只有自建了兼容网关时才改
> `DEEPSEEK_SEARCH_BASE_URL`。

**Embedding 不走环境变量**——一律本地推理：

```powershell
# 默认在 pretrain_models/ 下（本课共用目录 八斗课程/pretrain_models/），
# 代码从当前文件位置向上逐级查找，两种目录树都能找到。要指到别处：
$env:PRETRAIN_ROOT = "D:\models"     # 多个用分号隔开
```

### 1.3 没有 Key 也能验证的部分

| 命令 | 验证了什么 |
|---|---|
| `python knowledge/parse.py --corpus data/cetc --limit 1 --force` | 解析链路能读 PDF、产出块（单份 2–3.5 分钟） |
| `python knowledge/graph_query.py --graph data/cetc/graph` | 图谱能加载，26 节点 / 110 边 |
| `python knowledge/retrieve.py --query "..." --mode vector` | 索引能加载，检索通 |
| `python eval/rag_eval.py --mode vector --skip-generate` | 检索层评测与命中率 |
| `python eval/graph_eval.py` | 图题判定（不含向量对照时不需要索引） |
| `python knowledge/bench_index.py` | 四种索引基准 |
| `python -c "from tools.registry import get_specs; print([t['name'] for t in get_specs()])"` | 工具注册表可导入，显示三个工具 |

---

## 2. 各步骤流程

### 2.1 `knowledge/parse.py` — PDF → 带页码的块

```powershell
python knowledge/parse.py --corpus data/cetc
python knowledge/parse.py --corpus data/cetc --limit 1 --force   # 先试一份
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--corpus` | 必填 | 语料根目录，读 `raw_pdf/`，写 `parsed/` |
| `--limit` | 全部 | 只处理前 N 份，调试用 |
| `--force` | 关 | 已解析过的也重做（默认跳过，所以可断点续跑） |

预期：单份 2–3.5 分钟。产物 `parsed/<doc_id>.json`，每个块含
`content` / `page_num` / `page_end` / `section_path` / `block_type` / `is_ocr` / `raw_table`。

**注意**：`--limit 1 --force` 会把 `_parse_summary.json` 覆盖成只含那 1 份。
要保留完整汇总，重跑后先把原汇总备份，或全量重跑。

### 2.2 `knowledge/chunk.py` — 块 → 可检索的分块

```powershell
python knowledge/chunk.py --corpus data/cetc
python knowledge/chunk.py --corpus data/cetc --table_mode markdown   # 对照实验
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--target` | 500 | 目标块大小（字符） |
| `--min_size` | 80 | 低于此长度的尾巴并回上一块（不丢弃） |
| `--table_mode` | `rows` | `rows` 按行分段（推荐）/ `markdown` 整表 / `off` 不特殊处理 |

预期：产出 `chunks/chunks_target500.json`，约 11,000 块。
终端会打印「合计 N chunks（表格 N，短块 N）」与长度分位——表格块应占六成左右，
截断与拆断数字两项应该是 **0 / 0**，不是就说明处理逻辑被改坏了。

### 2.3 `knowledge/index.py` — 建索引

```powershell
python knowledge/index.py --corpus data/cetc --model qwen3
python knowledge/index.py --corpus data/cetc --model bge-small      # 512 维对照
```

预期：`data/cetc/index_qwen3/` 下出现 `faiss.bin`（43 MB）、`bm25.pkl`（26 MB）、
`chunks.json`、`embed_meta.json`、`index_meta.json`。GPU 上约 5–10 分钟。

> **不要用文件大小判断索引是否被替换**：维度与条数不变时，新旧 `faiss.bin` 字节数完全相同。
> 要比就比 SHA256。

### 2.4 `knowledge/retrieve.py` — 检索自测（最快的环境检查）

```powershell
python knowledge/retrieve.py --query "萤石网络2024年的营业收入是多少" --company 萤石网络 --year 2024 --mode vector
python knowledge/retrieve.py --query "营业收入" --mode hybrid --top_k 3
```

| 参数 | 说明 |
|---|---|
| `--mode` | `vector` / `bm25` / `hybrid` |
| `--company` `--year` | 元数据过滤（**前置过滤**，不是先取再筛） |
| `--top_k` | 返回条数 |

看两点：能不能出结果、命中页是不是财报页（而不是封面页）。
如果 top-5 全是封面与公司简介，说明查询改写没生效。

### 2.5 `knowledge/pipeline.py` — 检索过程的「可观测版」

这是演示页面第 ① 页的后端，把每个中间阶段都留下来：

```python
from knowledge.pipeline import retrieve_debug

out = retrieve_debug("萤石网络2024年的营业收入是多少", company="萤石网络", year="2024")
out["rewritten"]        # 改写后的查询
out["rewrite_removed"]  # 删掉了哪些成分
out["stages"]["vector"] # 向量召回 20 条
out["stages"]["bm25"]   # BM25 召回 20 条
out["stages"]["fused"]  # RRF 融合（含每一路的贡献分）
out["stages"]["final"]  # 最终 5 条
out["prompt"]["system"] # 实际注入模型的系统提示
out["prompt"]["user"]   # 实际注入模型的用户消息（含资料）
out["timing"]           # 每一步耗时
```

命令行没有入口，它由 `service/app.py` 的 `/retrieve` 使用；也可以像上面那样直接 import。

### 2.6 `knowledge/extract_graph.py` 与 `graph_query.py` — 图谱

```powershell
python knowledge/extract_graph.py --corpus data/cetc       # 抽图 → data/cetc/graph/
python knowledge/graph_query.py --graph data/cetc/graph    # 跑四类示例查询
python knowledge/graph_query.py --graph data/cetc/graph --to-neo4j data/cetc/graph/graph.cypher
```

`extract_graph.py` 只用正则与表结构，**不调 LLM**，可复跑。
它输出每条边的 `source`（`rule` / `curated`）与 `evidence`，方便审计。
`graph_query.py` 是内存图 —— 不需要 Neo4j 服务也能跑；需要 Cypher 时用
`--to-neo4j data/cetc/graph/graph.cypher` 导出，再用任意 Neo4j 客户端导入。

### 2.7 `knowledge/bench_index.py` — 四种索引同场实测

```powershell
python knowledge/bench_index.py
python knowledge/bench_index.py --nlist 200 --nprobe 16    # 调参看召回怎么变
```

产出 `outputs/bench/index_bench_<时间戳>.json`，含每个索引的中位耗时、p95、召回、体积、建索引耗时。

### 2.8 `knowledge/bench_chroma.py` — Chroma 嵌入式

```powershell
python knowledge/bench_chroma.py            # 1,000 条
python knowledge/bench_chroma.py --full     # 全部 10,997 条
```

不需要起服务、不需要 Docker。它显式传入 embeddings，**不会**去拉默认的 ONNX 模型。

### 2.9 `eval/rag_eval.py` — 检索层 + 生成层 + 归因

```powershell
python eval/rag_eval.py --mode vector --skip-generate   # 只测检索（秒级）
python eval/rag_eval.py --mode bm25
python eval/rag_eval.py --mode hybrid
python eval/rag_eval.py --mode vector                   # 加生成（每题一次 LLM）
```

输出两行关键数字：

```
命中主表页  Hit@1 57%  Hit@3 71%  Hit@5 71%  MRR 0.643
取到证据    Ev@1  71%  Ev@3  93%  Ev@5  93%  MRR 0.809
（两者差额 = 证据取到了、但没定位到主表页：21 个百分点）
```

产物 `outputs/rag_eval/rag_<mode>_<时间戳>.json`，含逐题明细（每题的 top-5 页码与答案）。

### 2.10 `eval/graph_eval.py` — 图题四类判定

```powershell
python eval/graph_eval.py                 # 只跑图侧
python eval/graph_eval.py --compare-rag   # 同时把同样 10 题交给向量检索做对照
python eval/graph_eval.py --compare-rag --llm   # 再让两条链路各生成一段 LLM 回复做对比
```

图题判三件事：答案、**路径**、**否证**。
判定语义分 all / any（数值有多种写法用 any，「列全 5 家」用 all），混用会把正确系统判成不及格。

加 `--compare-rag` 会逐题并排打出两条链路的实际结果：题面、图链路给出的答案、
检索链路取到的 top-5 页码、命中了哪些关键字、缺哪些、以及这条判定用的是什么口径。
比只看一个「3/10」有用——能看出检索到底是「什么都没捞到」还是「捞到了但凑不齐」。

再加 `--llm` 会把两条链路的结果**各自交给模型**生成一段自然语言回复，逐题并排显示：

- 图链路：把 `query_graph` 返回的那段结构化文本交给 `knowledge/summarize.py` 里的 `summarize_graph`
- 检索链路：把 top-k 原文交给 `summarize_context`（内部复用页面那条链路的提示词）

两条链路的提示词刻意不同——输入形态本来就不同（一个是关系集合、一个是原文段落），
用同一套反而是误导。这一步每题两次模型调用，所以是独立开关，不进默认回归。
它能看到结构化答案看不到的东西：**同样的模型，上下文不全时会答出一个「有依据但问错对象」的答案**。

### 2.11 `eval/ragas_compare.py` — RAGAS 对照（可选）

```powershell
pip install ragas langchain-openai langchain-huggingface
python eval/ragas_compare.py --limit 3
```

慢（每题多轮 LLM 调用）、要花钱。定位是**阶段性体检**，不是回归。
跑完先检查有没有 NaN —— embeddings 接口混用时会静默算成 NaN。

### 2.12 `eval/bench_latency.py` — 端到端延迟拆解

```powershell
python eval/bench_latency.py
```

回答「优化该往哪放」：一次检索 328 ms 里编码占 277 ms（84%），换索引省下的十来毫秒 看不见。

### 2.13 `tools/probe_pages.py` 与 `gen_gold_pages.py` — 标 gold 页

```powershell
python tools/probe_pages.py 002368_2024_太极股份 研发投入 --top 3
python tools/gen_gold_pages.py            # 打印建议，不改文件
python tools/gen_gold_pages.py --write    # 写回题集
```

`probe_pages` 是关键词 → 页码反查；`gen_gold_pages` 按「数值出现过的所有页」机械生成 gold。
**不要凭印象标 gold** —— 同一数字在年报里出现在 5~10 个页面上，只标一页会把正确召回判成失败。

### 2.14 `service/app.py` — 检索过程观察台（本周演示界面）

```powershell
uvicorn service.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

**启动会先预热，这一步不能省**：`Retriever` 初始化只读 FAISS 与 BM25 索引，
embedding 模型是懒加载的（第一次 encode 才加载权重，实测 100 秒级），
jieba 分词器也要首次调用才建前缀词典。所以启动流程会真跑一次完整检索，
预热通常 90–130 秒，之后每次查询约 0.7 秒。

页面顶部有「已就绪 · 预热 Ns」徽标，等它变绿再操作。

四个页签：

| 页签 | 看什么 | 对应接口 |
|---|---|---|
| ① 检索与生成 | 改写 → 过滤 → 编码 → 两路召回 → RRF → 拼上下文 → 注入文本 → 生成回答 | `POST /retrieve`、`POST /ask` |
| ② 图谱查询 | 自然语言提问 → 路由依据 → 等价 Cypher → 结构化边 → 总结 → **LLM 回复** | `POST /graph`、`POST /graph/summarize` |
| ③ Agent 选工具 | 三个查询工具（检索 / 图谱 / 联网）+ `spawn_subagent`，流式显示主 Agent 与子 Agent 的 Thought / 参数 / 工具输出 | `POST /agent`（SSE） |
| 说明 | 整个项目的文件地图 + 两个指标口径 | — |

其它接口：`GET /health`（就绪状态与预热耗时）、`GET /meta`（语料范围、示例问题、工具清单）。

> 第 ① 页第 8 步「生成回答」默认不自动跑：前 7 步本地计算（0.7 秒、零成本），
> 只有这一步花一次 API 调用。点下去后页面会核对「本次实际发送的字符数」
> 与第 7 步展示的注入文本是否一致。

Agent 的命令行入口见下一节 §2.16。

### 2.15 `tools/websearch.py` — 联网搜索（DeepSeek Search API）

直接调用：

```python
from tools.websearch import web_search

r = web_search("海康威视 最新公告", top_k=5, recency="month")
print(r["ok"], r["error_type"], r["latency_ms"])
print(r["content"])
```

| 参数 | 说明 |
|---|---|
| `query` | 搜索词；支持 `site:`、`after:`、`before:`、`lang:`、`-关键词`、`"精确短语"` 等语法 |
| `top_k` | 返回条数，默认 5，最多 10 |
| `need_content` | `true` 时附网页正文节选，默认 `false`（只给摘要，省上下文） |
| `recency` | `day` / `week` / `month` / `year`，内部转成 `after:YYYY-MM-DD` |

接口：`POST https://api.deepseek.com/v1/tools/search`，计费 5 元 / 1000 次成功请求。
返回值结构与 `search_report` / `query_graph` 一致（`ok / content / error_type / latency_ms / data`）；
408 / 429 / 5xx 与超时自动重试 2 次，空结果返回 `ok=True, error_type="empty"`。
在 Agent 里不需要手动调用，模型会根据问题自行路由到它。

### 2.16 Agent 用法（三个查询工具 + subagents）

命令行（最简单）：

```powershell
python main.py "萤石网络2024年的营业收入是多少"   # → search_report
python main.py "萤石网络的间接控股股东是谁"       # → query_graph
python main.py "海康威视最近有什么新动态"         # → web_search
python main.py "对比萤石网络与海康威视2024年的营业收入"  # 可能由主 Agent 派发子 Agent
python main.py "问题" --max-steps 6 --json        # 控制步数 / 输出完整轨迹 JSON
```

网页：见 §2.14，等「已就绪」后打开第 ③ 页「Agent 选工具」。

Python：

```python
import asyncio
from modes.function_call.runner import run

traj = asyncio.run(run("海康威视最近有什么新动态", max_steps=8))
print(traj.final_answer)
print(traj.to_dict())          # 每步工具名、参数、耗时、错误
```

底层循环：`from harness.react import run_agent` + `from modes.function_call.runner import FunctionCallProvider`，
`asyncio.run(run_agent("问题", FunctionCallProvider(), max_steps=8))`。

**Subagent 规则**（实现在 `harness/react.py`，不注册进 `tools/registry.py`）：

> 完整说明（规则、流程图、轨迹与 SSE 事件、设计理由、当前限制）见 [SUBAGENT_GUIDE.md](SUBAGENT_GUIDE.md)。

- 只有顶层 Agent 会看到 `spawn_subagent(task)`；一次顶层问答最多派发 **3** 个子 Agent，
  第 4 次调用会作为失败的工具调用返回，不会执行新的子 Agent。
- 子 Agent 使用独立上下文（只有 `system + task`），可用 `search_report` / `query_graph` / `web_search`，
  最多 6 步工具调用；它的最终回答作为父 Agent 的工具观察回填。
- 子 Agent 不能再派发子 Agent：它的工具清单里没有 `spawn_subagent`，执行层也会拒绝该调用。
- 完整轨迹在 `traj.to_dict()["subagents"]`（含每个子 Agent 的 `task` / `answer` / `trajectory`）；
  CLI `--json` 可直接查看。网页第 ③ 页会按子 Agent 分块展示子步骤与回答。
- 事件流里，子 Agent 相关事件为 `subagent_start` / `subagent_tool_start` / `subagent_step` / `subagent_end`。

### 2.17 `.dsh/skills/llm-daily-report/` — 大模型日报（项目级 Skill）

项目内置 DSH 项目级 skill，文件在 `.dsh/skills/llm-daily-report/`：

- `SKILL.md`：检索、核验、筛选、写作、保存与交付规则；
- `references/report-template.md`：固定的日报 Markdown 模板；
- `references/quality-checklist.md`：交付前检查清单；
- `scripts/generate_daily_report.py`：复用本项目 `tools/websearch.py` 与
  `common/llm_client.py` 的命令行生成脚本。

在项目目录下开启的 DSH 会话会自动发现该 skill。直接提出「生成今天的大模型日报」
之类需求时，agent 会按 skill 的流程检索、核验并写作，默认把日报保存到
`outputs/daily_reports/YYYY-MM-DD_大模型日报.md`。

命令行方式（需要已安装 requirements 中的依赖，并配置 §1.2 的 Key）：

```powershell
python ".dsh/skills/llm-daily-report/scripts/generate_daily_report.py"
python ".dsh/skills/llm-daily-report/scripts/generate_daily_report.py" `
  --date 2026-12-24 --out "outputs/daily_reports/2026-12-24_大模型日报.md"
python ".dsh/skills/llm-daily-report/scripts/generate_daily_report.py" --help
```

| 参数 | 说明 |
|---|---|
| `--date` | 目标日期 `YYYY-MM-DD`（北京时间）；省略则取今天；不能晚于今天 |
| `--out` | 输出路径；省略则写入 `outputs/daily_reports/YYYY-MM-DD_大模型日报.md` |
| `--max-searches` | `web_search` 调用上限，默认 10 |
| `--force` | 输出文件已存在时覆盖（默认拒绝覆盖） |
| `--print` | 把完整日报同时打印到 stdout |
| `--quiet` | 隐藏检索进度日志 |

脚本只向模型暴露 `web_search` 工具，关闭了其余两个工具，因此适合作为「日报」的
自动化入口；检索失败/空结果时会把真实错误或缺失情况交给模型，由日报如实说明检索受限。
脚本只负责生成和保存，关键数字与链接仍需按 `references/quality-checklist.md` 抽查。

---

## 3. 作为模块调用

### 3.1 三行做一次检索

```python
from pathlib import Path
from knowledge.retrieve import Retriever

r = Retriever(Path("data/cetc/index_qwen3"))
hits = r.search("萤石网络2024年的营业收入是多少", top_k=5,
                company="萤石网络", year="2024", mode="vector")
for h in hits:
    print(h["rank"], h["company"], h["year"], f"p{h['page']}", round(h["score"], 3))
```

- `mode`：`vector` / `bm25` / `hybrid`；
- 传了 `company` / `year` 就会走**前置过滤**（正确做法），不要自己先筛列表再按下标取。

### 3.2 查图谱

```python
from pathlib import Path
from knowledge.graph_query import GraphQA

qa = GraphQA(Path("data/cetc/graph"))
print(qa.chain_to_ultimate("萤石网络")[0])        # 最长的那条控股链
print(len(qa.listed_under()))                     # 中国电科控制的上市公司名单
print(qa.has_direct_edge("国睿科技", "四创电子"))  # 否证题：返回空列表 = 没有直接边
```

### 3.3 把一句自然语言问句路由成图谱查询

```python
from tools.kg import route_question, query_graph

r = route_question("国睿科技和四创电子之间有没有直接关联交易")
print(r["op"], r["company"], r["party"], r["reason"])
# exists  国睿科技股份有限公司  四创电子股份有限公司  命中「有没有」...
print(query_graph(r["op"], company=r["company"], party=r["party"])["content"])
```

路由是**关键词规则**，不调 LLM：可复现、可解释、每次结果一样。

### 3.4 单独用 embedding（比如给别的项目做索引）

```python
from knowledge.local_embedding import get_embedder

emb = get_embedder("qwen3")                        # 单例，重复调用不会重载权重
vecs = emb.embed_documents(["第一段", "第二段"])     # 文档侧：不加指令
qv = emb.embed_query("要查什么")                    # 查询侧：自动加指令
```

**文档侧不加指令、查询侧加**，这是这类非对称模型的要求，只改一边会静默掉点。

### 3.5 直接调用 web_search

```python
from tools.websearch import web_search

r = web_search("中电科 上市公司 最新新闻", top_k=3, need_content=False)
if r["ok"]:
    for item in r["data"]["results"]:
        print(item["title"], item["url"], item.get("date"))
else:
    print(r["error_type"], r["content"])
```

---

## 4. 调试与常见问题（FAQ）

**Q1：`FileNotFoundError: 未找到本地 embedding 模型`**
模型没放在能找到的位置。三种解法：放到 `pretrain_models/Qwen3-Embedding-0.6B`；
或放在项目内 `models/`；或设 `$env:PRETRAIN_ROOT`。
报错信息里会列出**所有尝试过的路径**，按那个顺序排查最快。

**Q2：`IndexError` 或检索结果莫名其妙错位**
多半是先取结果再筛元数据列表。FAISS 返回的是全量行号，必须用 `IDSelectorBatch` 前置过滤。

**Q3：top-5 全是封面页 / 公司简介**
查询改写没生效，或者公司名年份同时出现在查询与过滤里。

**Q4：检索指标比文档里的低**
先确认是不是同一批题、同一套 gold。`gold_pages` 是**页码集合**，只标一页会低估命中率。
另外索引基准与延迟这类数字**每次跑都有 ±15% 波动**（GPU 状态、缓存），不要当固定值追。

**Q5：混合模式比单路还差，是不是代码写错了**
不是。RRF 按排名融合，一路排得很后会把另一路的第 1 名拖下水。这是本课的实测结论。

**Q6：换 embedding 模型后指标全变了**
维度与相似度分布一起变了，必须重建索引，任何阈值都要重新标定。

**Q7：RAGAS 指标是 0 或 NaN**
两件事：新旧 embeddings 接口混用（会静默 NaN）、同步 client 跑 async 指标（会报错）。

**Q8：`graph_eval.py` 报错找不到图**
先跑 `python knowledge/extract_graph.py --corpus data/cetc` 生成 `data/cetc/graph/`。

**Q9：`web_search` 报 401 / 402 / 429，或一直返回空**
401 检查 `DEEPSEEK_API_KEY` / `LLM_API_KEY` 是否有效；402 是 DeepSeek 账号余额不足；
429 / 5xx 会自动重试 2 次，仍失败就稍后再试。返回空时看 `error_type`：
`empty` 表示确实没搜到，不是工具故障。`DEEPSEEK_SEARCH_BASE_URL` 只影响搜索接口，
不影响 Chat 模型的 `LLM_BASE_URL`。

**Q10：页面显示「预热中」很久**
正常，90–130 秒。embedding 模型首次加载 + jieba 建词典都在这一步。
启动日志里会打印「预热完成 N ms」。

**Q11：跑评测很慢**
检索层不调 LLM，是秒级的；慢的一定是生成层（每题一次 LLM）。调试用 `--skip-generate`。

**Q12：想看上一讲那套 agent 级评测（32 条用例）**
那套评测依赖 `agent_eval/` 与 `judge/`，测的是行情/新闻类工具，已随那批工具下线从本包移除。
知识层评测请用 `rag_eval.py` / `graph_eval.py`，两者不依赖已移除的内容。

---

## 5. 产物路径速查

| 产物 | 路径 |
|---|---|
| 解析结果 | `data/cetc/parsed/<doc_id>.json` |
| 解析汇总 | `data/cetc/parsed/_parse_summary.json` |
| 分块结果 | `data/cetc/chunks/chunks_target500.json` |
| 向量索引 | `data/cetc/index_qwen3/faiss.bin` |
| BM25 索引 | `data/cetc/index_qwen3/bm25.pkl` |
| 图谱节点 / 边 | `data/cetc/graph/nodes.jsonl`、`edges.jsonl` |
| Cypher 导出 | `data/cetc/graph/graph.cypher` |
| 检索评测 | `outputs/rag_eval/rag_<mode>_<时间戳>.json` |
| 图题评测 | `outputs/graph_eval/graph_<时间戳>.json` |
| RAGAS 对照 | `outputs/rag_eval/ragas_compare.json`（**需装 ragas 并联网；本包未附该产物**） |
| 索引基准 | `outputs/bench/index_bench_<时间戳>.json` |
| Chroma 基准 | `outputs/bench/chroma_bench_<时间戳>.json` |
| 延迟拆解 | `outputs/bench/latency_bench_<时间戳>.json` |
