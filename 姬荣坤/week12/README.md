# Week12 作业：主 Agent + subagent 工具

在 week11 的本地 RAG 问答 Agent 上增加了两个工具：

- `parse_pptx`：解析任意本地 `.pptx` 的文字、表格、讲者备注；
- `subagent`：主agent派生子agent干活。

主agent原有 `search_knowledge` 保留（《记忆与技能》的 42 页图文知识库，BM25 + BiEncoder 各 top10 → RRF）。

## 核心约束

| 约束 | 实现 |
|---|---|
| 主agent最多调用 3 个子agent | `SubagentRunner` 维护不可绕过的预算计数（页面可设 0~3），第 4 次直接返回错误 |
| 子agent不能再派生 | 子agent的 Provider 只包含 `parse_pptx`；`subagent` 只存在于主agent的工具集 |
| 子agent只能用自己的 parse 工具 | 子agent没有 `search_knowledge`，也没有 `subagent` |
| 子agent独立上下文 | 子agent只收到主agent写的 `task`，看不到主对话 |
| 只回最终结论 | 主agent只收到子agent最终答案、步数、tokens、耗时；可用 `--save-trace` 另存子agent轨迹用于调试 |
| depth / 权限只减不增 | 最深 1 层；子agent工具集是主agent的子集 |
| 并行调用 | 主agent在同一条 assistant 消息里发多个 `subagent` 调用时，由线程池并行执行；同一子agent内部仍按自己的 ReAct 循环顺序执行 |

子agent的工具调用会真正执行，由子agent自己的 ReAct 循环完成；主agent不会替子agent执行。

## 主agent的三个工具

1. **`search_knowledge`**
   - 原有 week11 RAG：42 页《记忆与技能》；
   - BM25 与 BiEncoder（Qwen3-Embedding-0.6B）各召回 top10，RRF 融合；
   - 支持 `search / slide / outline`。
2. **`parse_pptx`**
   - 输入任意 `.pptx` 的绝对路径；
   - `mode="full"` 返回标题、页数、目录和每页的文字/表格/讲者备注；
   - `mode="outline"` 只返回目录；
   - 纯本地、纯文本解析，不调用模型、不消耗 API token；
   - 不包含图片内部信息，只标记“本页含图片/图表”。
3. **`subagent`**
   - 输入 `task`（自包含，必须包含文件绝对路径、目标、输出格式）和可选 `label`；
   - 可在同一条 assistant 消息里并行调用多次（最多 3 次）；
   - 子agent只有 `parse_pptx`；
   - 返回 `answer / steps / usage / elapsed_s / started_at / finished_at / subagent_id / used / remaining / can_spawn_subagent`。

## 目录

```text
D:\deeplearning\week12\homework\
├─ agent\
│  ├─ react_agent.py          # 多工具 ReAct、SubagentRunner、CLI
│  ├─ web_app.py              # FastAPI：max_subagents、三工具流式事件
│  └─ web\                    # 网页：parse_pptx / subagent 工具卡片
├─ tools\
│  ├─ knowledge_base.py       # 原 week11 知识库工具
│  └─ pptx_parser.py          # 新增：任意 PPTX 文本解析
├─ tests\
│  ├─ test_subagent_limits.py  # 离线验证：3 个上限、4th 拒绝、子工具集、禁止嵌套
│  └─ test_subagent_parallel.py # 离线验证：三个子agent在 barrier 上真正并发
├─ data\
│  ├─ ...                     # week11 主知识库（保留）
│  └─ subagent_test\
│     ├─ with_subagents.json  # 并行版：主agent + 3 个并行子agent 的完整轨迹
│     ├─ with_subagents_serial.json # 改造前串行版轨迹（对比用）
│     ├─ main_only.json       # 主agent自己解析三份 PPTX 的对照运行
│     ├─ metrics.json         # 并行/串行/主agent对照的结构化指标
│     ├─ prompt_*.txt         # 复现用的提示词
│     └─ ui-parallel.png      # 网页中三个并行子agent卡片的实测截图
├─ README_WEEK11.md           # 原 RAG 基础说明（保留）
├─ RESULT_WEEK11.md           # 原 week11 实测（保留）
├─ README.md                  # 本文件
├─ RESULT.md                  # Week12 子agent实测
├─ requirements.txt
└─ result (2).md              # 用户自己的 week11 结果笔记
```

## 运行

### 1. 环境

```powershell
cd D:\deeplearning\week12\homework
pip install -r requirements.txt
```

依赖：`openai`、`fastapi`、`uvicorn`、`python-pptx`、`numpy`、`torch`、`transformers`、`pywin32`。主知识库的 embedding 模型为：

```text
D:\deeplearning\week10\homework\qianwen   # Qwen3-Embedding-0.6B
```

API key：

```powershell
$env:DEEPSEEK_API_KEY = "sk-..."
```

### 2. 命令行：主agent + 最多 3 个子agent

```powershell
cd D:\deeplearning\week12\homework
$py = "D:\Users\52963\anaconda3\python.exe"
$q = Get-Content .\data\subagent_test\prompt_with_subagents.txt -Raw -Encoding UTF8
& $py agent\react_agent.py $q `
  --no-auto-retrieve `
  --max-subagents 3 `
  --max-steps 12 `
  --subagent-max-steps 4 `
  --max-tokens 12000 `
  --save-trace .\data\subagent_test\with_subagents.json
```

- `--max-subagents 3` 是上限；写 0 可禁用 subagent；
- 超过 3 次会在第 4 次调用时返回“已达到子agent上限”；
- `--no-auto-retrieve` 用于本次解析实验，避免自动检索《记忆与技能》主知识库；
- 不加该参数时，主知识库问答仍走自动检索。

### 3. 命令行：主agent自己解析（不派子agent）

```powershell
$q2 = Get-Content .\data\subagent_test\prompt_main_only.txt -Raw -Encoding UTF8
& $py agent\react_agent.py $q2 `
  --no-auto-retrieve --max-subagents 0 --max-steps 8 --max-tokens 12000 `
  --save-trace .\data\subagent_test\main_only.json
```

### 4. 离线测试（不调用 API）

```powershell
& $py tests\test_subagent_limits.py
& $py tests\test_subagent_parallel.py
```

当前通过：

```text
OK: 3 children accepted; 4th rejected; child tools = ['parse_pptx']
OK: main tools with subagents = ['search_knowledge', 'parse_pptx', 'subagent']
OK: main tools with max_subagents=0 = ['search_knowledge', 'parse_pptx']
OK: 3 subagents ran concurrently; total=0.00s
```

### 5. 网页

```powershell
& $py agent\web_app.py --port 8011
# 打开 http://127.0.0.1:8011
```

左侧新增“主agent最多子agent数”（0~3），默认 3。侧边栏还有一个
“对比实验：主agent + 3 个并行子agent”的示例按钮，填入完整测试提示词。

网页现在能展示：

- `parse_pptx` 卡片：文件、标题、页数、目录、完整解析文本（可折叠）；
- `subagent` 卡片：任务、子agent最终结论、steps、tokens、耗时、tools、
  depth、remaining、can_spawn_subagent；
- 原有自动检索 / search_knowledge / 最终答案卡片。

![网页中三个并行 subagent 工具卡片](data/subagent_test/ui-parallel.png)

## 本次实测

测试文件：

```text
A = D:\deeplearning\week12\week12-开源Harness对比\week12_开源Harness对比.pptx
B = D:\deeplearning\week9\第九周 Agent与工具\week9-Agent与工具\week9-Agent与工具\week9_Agent与工具.pptx
C = D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\week8_去重与相似.pptx
```

页面数：A=40，B=52，C=50；共 142 页。

### 主agent + 3 个并行子agent

主agent实际执行：

```text
subagent(A) ∥ subagent(B) ∥ subagent(C)
→ parse_pptx(A) → parse_pptx(B) → parse_pptx(C) → final
```

- 在**同一条 assistant 消息**里一次发出 3 个 `subagent` 调用；3 个 `tool_start` 时间戳相同，子agent并发执行；
- 6 次工具调用，总耗时 **30.81s**，总 tokens **194,503**（其中 3 个子agent合计 56,307；主agent侧 138,196）；
- 子agent阶段墙钟时间 **8.73s**（串行版为 15.97s）；3 个子agent中耗时最长的是 8.732s，说明是并行等待而不是相加；
- 3 个子agent都只调用了 1 次 `parse_pptx`，steps=1，工具集均只有 `["parse_pptx"]`；
- 3 个子agent返回 `can_spawn_subagent=false`、depth=1；
- 主agent之后自己真正调用了 3 次 `parse_pptx`，没有只复述子agent结论。
- 即使提示词没有明确写“并行”，系统提示也会要求主agent在同一轮发多个调用；`parallel_natural_smoke.json` 验证了这一点。

### 主agent自己解析

- 3 次 `parse_pptx` 调用；
- 15.139s；
- 与子agent的结果对比：标题、页数、section 目录、5 条摘要及页码一致，无事实性错误或漏章节；主agent的摘要保留了更多表格/数字细节。

### 串行/并行对照

| 运行 | 子agent阶段墙钟 | 总耗时 | 总 tokens |
|---|---:|---:|---:|
| 串行版（`with_subagents_serial.json`） | 15.97s | 37.66s | 214,306 |
| 并行版（`with_subagents.json`） | **8.73s** | **30.81s** | 194,503 |

### 用量

详见 [RESULT.md](RESULT.md) 和 `data/subagent_test/metrics.json`。核心数字：

```text
主agent+3并行子agent: steps=6  tokens=194,503  其中子agent=56,307  main侧=138,196
主agent单独解析:  steps=3  tokens=106,238
```

> 子agent的 tokens 可由工具返回精确读取；主agent自己的 LLM 调用也会消耗 tokens，
> 由运行轨迹统计，不能从 `parse_pptx` 的返回值里读取。

## 设计边界

1. **多个子agent并行**：主agent在同一条 assistant 消息里同时发出多个 `subagent` 调用；ReAct 循环用 `ThreadPoolExecutor` 并发执行。并行分支要求同一轮 `tool_calls` 全部是 `subagent`；并行轮不要混入 `parse_pptx`（系统提示已要求）。单个子agent内部的工具调用仍按自己的 ReAct 顺序执行。
2. **预算按一次主agent运行计**：每次 CLI 运行或网页请求都有自己的预算（默认 3）。
3. **子agent初始上下文为空**：只看到主agent写的 task，不继承主对话；因此 task 必须写全。
4. **`parse_pptx` 不解析图片内部信息**：只返回文字、表格、讲者备注，并提示哪些页含图片；
   这是本次“解析 PPTX”实验的确定性离线工具。图片理解仍属于 week11 的 RAG 流程。
5. **子agent工具权限小于主agent**：只有 parse_pptx，没有 search_knowledge / subagent。
6. 旧的 week11 RAG 全部保留，详见 [README_WEEK11.md](README_WEEK11.md)。

## 验证结果文件

- [RESULT.md](RESULT.md)：测试设计、运行数据、逐项对比与限制；
- `data/subagent_test/with_subagents.json`：并行版完整主agent+子agent轨迹；
- `data/subagent_test/with_subagents_serial.json`：改造前串行版轨迹（对比用）；
- `data/subagent_test/main_only.json`：主agent自己解析的对照轨迹；
- `data/subagent_test/metrics.json`：结构化指标；
- `tests/test_subagent_limits.py`：预算/递归边界离线测试。
- `tests/test_subagent_parallel.py`：三子agent并发执行的离线测试。
