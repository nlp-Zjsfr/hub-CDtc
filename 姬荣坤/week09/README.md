# Week9 作业：简易 ReAct Agent（DeepSeek + 两个工具）

一个最小但完整的 ReAct Agent Harness：用 DeepSeek 做大模型大脑，在
`Thought → Action → Observation` 循环里调用两个工具，直到输出 `Final Answer`。

两个工具故意用了两种不同的接入方式，对应作业要求：

| 工具 | 文件 | 接入方式 | 作用 |
|---|---|---|---|
| 文本去重 / 相似度判断 | `tools/text_similarity_cli.py` | **CLI 模式**：agent 用 `subprocess` 启动独立进程，解析 stdout JSON | 判断两句话是否语义相似 / 重复，支持 7 种方法 |
| 算术计算器 | `tools/calculator.py` | **Function Calling 模式**：把 JSON Schema 放进 `tools=[...]`，处理原生 `tool_calls` | 用 Python `eval` 计算算术表达式 |

```
week9/homework/
├─ agent/
│  ├─ react_agent.py              # ReAct 主循环 + DeepSeek 客户端 + 两种工具调度
│  ├─ web_app.py                  # FastAPI 后端：/api/chat 流式 NDJSON
│  └─ web/                        # 前端页面（HTML/CSS/JS + 截图）
│     ├─ index.html
│     ├─ style.css
│     ├─ app.js
│     └─ screenshot.png
├─ tools/
│  ├─ text_similarity_cli.py      # 工具 1：CLI，多方法文本相似度
│  └─ calculator.py               # 工具 2：Function Calling schema + eval 计算
├─ requirements.txt
└─ README.md
```

---

## 1. 快速开始

### 1.1 环境

- Python：本机使用 `D:\Users\52963\anaconda3\python.exe`（Python 3.14）
- 依赖：`openai`、`torch`、`transformers`、`scikit-learn`、`numpy`
- week8 训练产物（默认路径，可用环境变量 `TEXT_MATCH_HOME` 覆盖）：

```
D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\
├─ data\train_sample_10k.jsonl
├─ data\validation.jsonl
├─ bert-base-chinese\
└─ outputs\
   ├─ biencoder\biencoder_best.pt
   ├─ biencoder\biencoder_triplet_best.pt
   └─ crossencoder\crossencoder_best.pt
```

安装依赖（如果本机还没装）：

```powershell
pip install -r requirements.txt
```

### 1.2 API key

代码按以下顺序读取：

1. `--api-key` 参数；
2. 环境变量 `DEEPSEEK_API_KEY`；
3. Windows 用户级环境变量（注册表 `HKCU\Environment`，用于当前终端没继承新变量的情况）。

```powershell
$env:DEEPSEEK_API_KEY = "sk-..."
$env:DEEPSEEK_BASE_URL = "https://api.deepseek.com"
$env:DEEPSEEK_MODEL_FLASH = "deepseek-flash"
```

> 如果 key 已经在「系统环境变量 / 用户环境变量」里配置，但当前终端读不到，
> 关掉终端重开即可；本项目的 agent 也会自动回退读用户级环境变量。

### 1.3 先单独验证两个工具

```powershell
cd D:\deeplearning\week9\homework

# 工具 2：计算器自检（6 个用例，含恶意表达式拦截）
python tools\calculator.py --self-test

# 工具 2：单次计算
python tools\calculator.py "(23*7+5)/2"

# 工具 1：列出所有方法及可用性
python tools\text_similarity_cli.py --list-methods

# 工具 1：判断两句话（CrossEncoder，最准）
python tools\text_similarity_cli.py --s1 "什么时候还款" --s2 "什么时候能进行还款" --method crossencoder

# 工具 1：多方法对比 + 多数投票
python tools\text_similarity_cli.py --s1 "什么时候还款" --s2 "什么时候能进行还款" --method all --json
```

工具 1 的单方法 JSON 输出：

```json
{
  "ok": true,
  "tool": "text_similarity",
  "method": "crossencoder",
  "method_label": "CrossEncoder",
  "sentence1": "什么时候还款",
  "sentence2": "什么时候能进行还款",
  "score": 0.995752,
  "threshold": 0.5,
  "threshold_source": "checkpoint",
  "similar": true,
  "label": 1,
  "verdict": "相似（重复）",
  "elapsed_ms": 9179.9
}
```

### 1.4 运行 agent

```powershell
cd D:\deeplearning\week9\homework

# 内置 demo：先判断相似，再算 (23*7+5)/2
python agent\react_agent.py

# 自定义任务（PowerShell 中外层用单引号，避免句子里的引号截断参数）
python agent\react_agent.py --task '判断“怎么改卡还款”和“怎样变更还款卡”是否相似，用 bm25 方法'

# 看完整 Thought / Action / Observation 轨迹
python agent\react_agent.py --task "..." --verbose

# 保存轨迹 JSON
python agent\react_agent.py --task "..." --save-trace agent\trace.json
```

> PowerShell 里如果任务包含英文双引号或中文智能引号（“ ”），建议外层用单引号：
> `python agent\react_agent.py --task '判断"句子A"和"句子B"是否相似'`。
> PowerShell 会把 `“ ”` 也当作字符串分隔符，直接用双引号包住会导致任务被截断。

内置 demo 的实际运行轨迹（`--max-steps 6`）：

```
[1] action      text_similarity {"sentence1": "什么时候还款", "sentence2": "什么时候能进行还款", "method": "crossencoder"}
[1] observation CrossEncoder: score=0.995752 threshold=0.5 similar=True
[2] tool_call   calculate('(23*7+5)/2') -> 83
[3] final       两句话相似（CrossEncoder 相似度 0.9958，超过阈值 0.5，判定为重复）。因此继续计算：... = 83

Final Answer
两句话相似（CrossEncoder 相似度 0.9958，超过阈值 0.5，判定为重复）。因此继续计算：(23×7+5)/2 = (161+5)/2 = 166/2 = **83**。
```

### 1.5 Web 页面（推荐）

```powershell
cd D:\deeplearning\week9\homework
python agent\web_app.py
# 打开 http://127.0.0.1:8000
```

页面可以自由输入任意任务，并实时展示工具调用、参数、返回 JSON 和实际 CLI 命令；详见第 2 节。

---

## 2. Web 前端：自由输入 + 实时工具轨迹

前面的 CLI 只能跑内置 demo。Web 页面解决两件事：

1. **自由输入任意任务**，不再只能运行写死的句子；
2. **看清 agent 是否真的调用了工具**：工具名、参数、返回 JSON、`exit_code`、实际 CLI 命令、耗时都展示在时间线里。

### 2.1 启动

```powershell
cd D:\deeplearning\week9\homework\agent
python web_app.py
```

然后打开：

```
http://127.0.0.1:8000
```

指定端口 / 被占用时换一个：

```powershell
python web_app.py --port 8010
# 或者
python -m uvicorn web_app:app --host 127.0.0.1 --port 8010
```

### 2.2 页面能做什么

- **左侧设置**
  - 模型：`deepseek-flash` / `deepseek-v4-pro`（来自环境变量）。
  - 相似度方法：`auto`、`crossencoder`、`biencoder`、`biencoder_triplet`、`bm25`、`tfidf`、`edit`、`llm`、`all`。
  - 最大 ReAct 轮数。
  - 示例 chips：点一下自动填入输入框，可继续编辑。
- **右侧聊天**
  - 自由输入任务，Enter 发送，Shift+Enter 换行。
  - 每一轮按时间线展示：
    - `THOUGHT`：模型本轮思考；
    - `ACTION`：工具名与参数；
    - `OBSERVATION`：工具返回（相似度、阈值、判定、`exit_code`、`transport`、实际命令、原始 JSON）；
    - `FUNCTION CALLING`：原生 `calculate` 调用与结果；
    - `FINAL ANSWER`：最终答案，可一键复制。
- **两种工具一眼区分**
  - 蓝色 `CLI` 徽章 = `text_similarity`，由独立 Python 子进程执行；
  - 绿色 `FUNCTION CALLING` 徽章 = `calculate`，由 DeepSeek 原生 `tool_calls` 调用；
  - 如果模型把 `text_similarity` 误发成原生 function call，卡片会同时显示 `FUNCTION CALL` + `CLI`，并注明“仍由 CLI 子进程执行”。
- **可核对性**
  - 每张结果卡都能展开“查看原始 JSON”；
  - CLI 卡还能展开“实际 CLI 命令”，直接看到 `python text_similarity_cli.py --s1 ...` 的完整命令；
  - 结果里的 `transport`、`exit_code`、`cli_command` 字段就是“工具确实被执行”的证据。
- **深链 / 自动运行**
  - 预填任务：`http://127.0.0.1:8000/?q=<urlencoded-task>`
  - 自动发送：再加 `&autorun=1`，可配合 `&method=crossencoder` 指定方法。
  - 例：`http://127.0.0.1:8000/?q=...&autorun=1&method=crossencoder`

![Web 页面截图](agent/web/screenshot.png)

*实际运行：CrossEncoder 判定相似 → Function Calling 计算 → Final Answer。CLI 卡展示 `transport=cli`、`exit_code=0`，并可展开实际命令与原始 JSON。*

> 每次发送都会启动一个新的 ReAct 循环；前端会把最近 3 轮对话作为参考上下文传给后端，因此可以做“换成 bm25 再判断一次”这类追问。

### 2.3 后端接口

| 接口 | 说明 |
|---|---|
| `GET /` | 聊天页面 |
| `GET /api/meta` | 模型、方法、可用性、API key 状态 |
| `GET /api/health` | 健康检查 |
| `POST /api/chat` | 请求体 `{message, method, max_steps, model, history}`，返回 NDJSON 流 |

流中的事件类型：

```
start        本次任务的模型/方法/轮数
model        模型思考或原生调用前的文本
action       文本协议 Action（工具名 + 参数）
observation  文本工具的执行结果
tool_call    原生 function calling 的参数与结果
final        Final Answer
error        错误
done         结束（总轮数、总耗时）
```

### 2.4 数据流

```text
浏览器 fetch('/api/chat')
  → FastAPI 启动一个线程运行 ReActAgent
  → agent 每次 _log() 触发 on_event 回调
  → 回调把事件放入 queue
  → StreamingResponse 逐行输出 JSON（NDJSON）
  → 浏览器逐行解析并渲染时间线
```

相关文件：`agent/web_app.py`、`agent/web/index.html`、`agent/web/style.css`、`agent/web/app.js`。

---

## 3. ReAct 循环是怎么实现的

`agent/react_agent.py` 的核心只有 `ReActAgent.run()` 一个循环：

```text
messages = [system, user]

for step in 1..max_steps:
    调用 DeepSeek（tools=[calculator schema]）
    ├─ 返回原生 tool_calls
    │    → 执行函数（calculate 或 text_similarity）
    │    → 追加 assistant(tool_calls) + tool(result)
    │    → continue
    ├─ 返回文本 Action
    │    → 解析 Action / Action Input
    │    → 执行 CLI 子进程
    │    → 追加 assistant(text) + user("Observation: ...")
    │    → continue
    └─ 返回 Final Answer
         → 结束，返回答案
```

几个关键设计：

1. **工具 1 是真正的 CLI**：`ToolRuntime.run_similarity()` 用
   `subprocess.run([sys.executable, text_similarity_cli.py, ...])` 启动独立进程，
   `cwd` 设为 `tools/`，并通过 stdout 的 JSON 拿结果。agent 和工具之间没有
   Python import 耦合，工具可以单独运行、单独替换。
2. **工具 2 是真正的 Function Calling**：`CALCULATOR_TOOL` 是标准 OpenAI
   JSON Schema；请求时放在 `tools=[...]`，`tool_choice="auto"`；模型返回
   `tool_calls` 后，agent 执行 `calculate()`，再以 `role="tool"` 把结果回填。
3. **两种协议可以混用**：一轮里模型可能先走文本 Action，再走原生函数调用，
   循环会分别处理。即使模型把 `text_similarity` 误写成原生函数调用，agent
   也能识别并仍然通过 CLI 执行（鲁棒性兜底）。
4. **思考过程默认关闭**：请求带 `extra_body={"thinking": {"type": "disabled"}}`，
   更快、更省 token，格式也更稳定；加 `--thinking` 可打开。
5. **失败可恢复**：CLI 超时、返回非 JSON、工具报错都会变成一条
   `Observation`/`tool` 结果回给模型，而不是直接崩溃。

---

## 4. 工具 1：文本去重 CLI

### 3.1 支持的方法

所有方法都来自 week8 文本匹配作业，模型已训练好；测试集指标见
`week8-文本匹配/homework/outputs/result.md`：

| method | 类型 | 测试 Acc | 测试 F1（相关类） | 说明 |
|---|---|---:|---:|---|
| `edit` | 词面 | 0.6379 | 0.7062 | 归一化 Levenshtein，纯字面 |
| `tfidf` | 词面 | 0.6559 | 0.7234 | 字符 1~3 gram TF-IDF 余弦 |
| `bm25` | 词面 | 0.6709 | 0.7232 | 单字 + 双字 BM25，对称归一化 |
| `llm` | 大模型 | 0.7600* | 0.8006* | DeepSeek zero-shot，600 条子集 |
| `biencoder` | 双塔 | 0.8238 | 0.8321 | BERT mean pooling 余弦 |
| `biencoder_triplet` | 双塔 | 0.8242 | 0.8390 | triplet + 难负例继续训练 |
| `crossencoder` | 交互 | **0.8469** | **0.8488** | `[CLS] s1 [SEP] s2 [SEP]` 二分类，推荐 |

\* LLM 一行是测试集第 400 条起 600 条子集的口径，与其他行不完全可比。

`--method auto`（默认）= 有 CrossEncoder checkpoint 就用它，否则退回 BM25。
`--method all` = 依次跑 `edit/tfidf/bm25/biencoder/crossencoder`，再多数投票；
加 `--include-llm` 会把 DeepSeek 也拉进来（会产生 API 费用）。

### 3.2 阈值：`dedup` 与 `report` 两种口径

result.md 里的词面阈值是「验证集正例 F1 最优」搜出来的，数值非常低
（编辑距离 0.0698、TF-IDF 0.0280、BM25 0.1054）。这样做 F1 评测没问题，
但直接拿去做去重，会把大量不相关句子判成重复。

所以 CLI 提供两种 profile：

| method | `--profile dedup`（默认，precision≈0.8） | `--profile report`（result.md 原值） |
|---|---:|---:|
| edit | 0.35 | 0.0698 |
| tfidf | 0.25 | 0.0280 |
| bm25 | 0.40 | 0.1054 |
| biencoder | checkpoint 0.6885 | 同左 |
| biencoder_triplet | checkpoint 0.4947 | 同左 |
| crossencoder | checkpoint 0.5 | 同左 |
| llm | 模型直接给 label | 同左 |

需要对齐 `result.md` 的复现口径时用 `--profile report`；做真实去重时用默认的
`dedup`。也可以用 `--threshold` 手动覆盖（只允许配合单一方法）。

### 3.3 性能说明

CLI 每次调用都是一个新进程，神经方法要重新加载 400MB checkpoint：

| 方法 | 典型耗时（本机） |
|---|---:|
| `edit` | < 0.1s |
| `bm25` | 0.2~0.4s |
| `tfidf` | 2~3s（sklearn 拟合 17k 句语料） |
| `crossencoder` | 8~13s（含 torch/transformers import、模型加载） |
| `all` | 12~15s（同一进程内复用，第二个模型只多 1s 左右） |

因此：**快速冒烟用 `bm25`/`edit`，正式判定用 `crossencoder`。**
默认 `--device auto` 对单对推理选择 CPU（省掉 CUDA 初始化和 H2D 拷贝，
实测比 GPU 快约 2~3 秒）；要强制 GPU 用 `--device cuda`。

### 3.4 其它参数

```text
--data-dir    week8 data 目录（TF-IDF/BM25 拟合语料）
--ckpt-dir    week8 outputs 目录（神经 checkpoint）
--bert-path   bert-base-chinese 路径（默认从 checkpoint/项目推断）
--json        只输出一行 JSON（agent 用这个）
--list-methods  列出方法、类型、可用性
--self-test   跑 4 条内置样例的冒烟自检
```

如果 week8 目录整体搬家，设置一次环境变量即可：

```powershell
$env:TEXT_MATCH_HOME = "D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework"
```

---

## 5. 工具 2：Function Calling 计算器

`tools/calculator.py` 暴露：

- `CALCULATOR_TOOL`：OpenAI / DeepSeek Function Calling 的 JSON Schema；
- `calculate(expression) -> dict`：真正计算，**永远不抛异常**，失败也返回结构化 JSON；
- CLI 入口：`python calculator.py "(23*7+5)/2"`。

按作业要求使用 Python 的 `eval`，但 eval 之前先做 **AST 白名单校验**：

- 只允许 `+ - * / // % **`、一元正负号、括号；
- 只允许数字常量、`pi/e/tau`、`sqrt/log/round` 等数学函数；
- 禁止属性访问、下标、lambda、推导式、赋值、导入等节点；
- 乘方指数必须是数字常量且 ≤ 1000，避免 `9**9**9` 这类 DoS；
- `eval` 的 globals 里 `__builtins__` 置空。

```powershell
python tools\calculator.py --self-test
python tools\calculator.py "(23*7+5)/2"          # 83
python tools\calculator.py "sqrt(16)+2**10"      # 1028
python tools\calculator.py "__import__('os')"    # 被白名单拦截
python tools\calculator.py "1/0"                 # 返回结构化错误
```

---

## 6. agent 的命令行参数

```text
task                    位置参数，任务描述；不传则用内置 demo
--task                  任务描述（与位置参数二选一）
--max-steps             最大 ReAct 轮数（默认 8）
--model                 模型名（默认 DEEPSEEK_MODEL_FLASH 或 deepseek-flash）
--temperature           默认 0
--max-tokens            单次回复上限（默认 1500）
--thinking              开启 DeepSeek thinking（默认关闭）
--api-key               覆盖 API key
--base-url              覆盖 base URL
--timeout               单次 LLM 请求超时（默认 120s）
--similarity-timeout    文本 CLI 超时（默认 300s）
--verbose               打印完整 ReAct 轨迹
--save-trace            把轨迹保存为 JSON
```

---

## 7. 作业要求对照

| 要求 | 实现位置 |
|---|---|
| 简易 agent / ReAct 循环 | `agent/react_agent.py` → `ReActAgent.run()` |
| 使用 DeepSeek 模型 | `DeepSeekClient`，默认 `deepseek-flash` |
| API key 从环境变量读取 | `env_or_registry("DEEPSEEK_API_KEY")`，支持用户级环境变量回退 |
| agent 代码放在 `week9/homework/agent` | `agent/react_agent.py` |
| 工具代码放在 `week9/homework/tools` | `tools/text_similarity_cli.py`、`tools/calculator.py` |
| 工具 1：文本去重，CLI 模式 | `ToolRuntime.run_similarity()` 用 `subprocess` 调 CLI |
| 工具 1：多种相似度判断方式 | `edit/tfidf/bm25/biencoder/biencoder_triplet/crossencoder/llm` |
| 工具 1：使用已训练模型 | 加载 week8 的 BiEncoder / CrossEncoder checkpoint |
| 工具 2：Function Calling 模式 | `CALCULATOR_TOOL` + `tools=[...]` + 原生 `tool_calls` |
| 工具 2：Python `eval` 做算术 | `calculator.calculate()` 的 `eval(...)`（AST 白名单） |

---

## 8. 已验证的结果

- `calculator.py --self-test`：6/6 通过，恶意表达式被拦截。
- CrossEncoder 打分与 week8 已保存的预测完全一致：
  - `什么时候还款` / `什么时候能进行还款` → 0.995752（week8: 0.995752）
  - `钱包密码忘了` / `没有密码管理啊我去那里找` → 0.004112（week8: 0.004112）
- BiEncoder 0.988799、BiEncoder(triplet) -0.142137，与 week8 一致。
- Agent 内置 demo 成功完成「CrossEncoder 判定相似 → calculate 计算 → Final Answer」。
- Agent 条件任务：相似时计算、不相似时跳过计算，均按预期完成。
- 工具 1 的 `--method all` 在正例上 5/5 票一致，`consensus.agreement=1.0`。
- Web 页面：
  - `GET /api/meta` 返回 9 个方法（含 auto/all）、2 个模型，API key 与计算器均可用；
  - `GET /`、`/static/app.js`、`/static/style.css` 均返回 200；
  - 流式混合任务实际事件序列：`action(text_similarity) → observation(transport=cli, exit_code=0) → tool_call(calculate, transport=function_calling) → final → done`；
  - 前端时间线正确显示 3 轮、2 次工具调用、相似度 0.995752、计算结果 83，并可通过“实际 CLI 命令”核对子进程调用。

---

## 9. 常见问题

**Q：提示没有 API key？**
设置 `DEEPSEEK_API_KEY`，或用 `--api-key`。Windows 下新设置的用户级变量
需要新开终端；本项目会自动回退读 `HKCU\Environment`。

**Q：神经方法很慢？**
CLI 每次都要重新加载 checkpoint。快速验证用 `--method bm25`；正式判定再用
`crossencoder`。`--method all` 会在同一进程里复用已加载的 torch。

**Q：找不到 checkpoint / 数据？**
设置 `TEXT_MATCH_HOME`，或用 `--ckpt-dir` / `--data-dir` / `--bert-path` 单独指定。

**Q：中文输出乱码？**
PowerShell 里先 `$env:PYTHONIOENCODING = "utf-8"`，或 `chcp 65001`。
脚本内部也会主动把 stdout/stderr 设成 UTF-8。

**Q：模型没有按 ReAct 格式输出？**
agent 有多层兜底：解析 `Action/Action Input`、解析 `{"tool": ...}` JSON、
接受原生 `tool_calls`、以及在完全没有工具调用时把模型文本当作最终答案。
需要看细节时加 `--verbose`。

**Q：为什么有时 `text_similarity` 显示为 `tool_call` 而不是 `action`？**
DeepSeek 有时会把提示词里的工具名直接发成原生函数调用。agent 对两种形式
都做了分发，且最终仍然通过 CLI 子进程执行工具 1，不影响“CLI 模式”的本质。
Web 页面遇到这种调用会同时显示 `FUNCTION CALL` + `CLI` 徽章，并在结果里给出
`transport=cli`、`exit_code` 和实际 CLI 命令。

**Q：Web 页面打不开？**
先在 `agent` 目录运行 `python web_app.py`，确认终端没有报错；默认地址是
`http://127.0.0.1:8000`。如果端口被占用，用 `python web_app.py --port 8010`。

**Q：怎么确认页面里的工具是真调用了，而不是模型编的？**
每张工具卡都有“查看原始 JSON”；CLI 卡还有“实际 CLI 命令”。可以核对：
`transport=cli`、`exit_code=0`、`cli_command`、`elapsed_ms`、`score`，以及
`score` 是否与 week8 已保存的预测一致。

**Q：每次发送会带上下文吗？**
每次都会启动一个新的 ReAct 循环，但前端会把最近 3 轮对话作为参考上下文
传给后端，所以可以追问“换成 bm25 再判断一次”。更早的对话不会带入。
