# Subagent（子 Agent）说明

> 一句话：主 Agent 可以通过 `spawn_subagent(task)` 把独立子任务交给子 Agent。
> 一次顶层问答最多派发 **3 个**子 Agent，子 Agent **不能再派发**子 Agent，
> 最终答案仍由主 Agent 核对并统一给出。

---

## 1. 用来做什么

`spawn_subagent` 适合把一个任务拆成**互不依赖**的子任务，例如：

- 对比多家公司、多个年份或多个口径，让每个子 Agent 负责一项；
- 先分开调研若干子问题，再由主 Agent 汇总。

不适合的场景：

- 一步就能查到的单点事实，直接调用 `search_report` / `query_graph` / `web_search`；
- 必须依赖主 Agent 当前对话上下文才能完成的步骤——子 Agent 看不到主对话。

`task` 是子 Agent 唯一能看到的任务输入，应写清**问题、范围（公司/年份等）和期望返回的内容**。

---

## 2. 核心规则

| 项目 | 具体行为 |
|---|---|
| 派发者 | 只有顶层 Agent 的工具清单和系统提示里会出现 `spawn_subagent`；标准入口是 `run_agent(..., allow_subagents=True)`（默认值） |
| 数量上限 | **3 个子 Agent / 一次顶层 `run_agent`**；第 4 次合法派发请求会收到失败的工具结果，不会执行新的子 Agent |
| 配额归属 | 一次顶层问答创建一个 `SubagentBudget(limit=3)`；合法派发即占用一个编号，包含最终执行失败的子 Agent；参数非法不占名额 |
| 子 Agent 工具 | 继承传入 Provider 的基础工具；本项目的 `FunctionCallProvider` 提供三个查询工具：`search_report` / `query_graph` / `web_search` |
| 禁止递归 | 子 Agent 的工具清单里没有 `spawn_subagent`，系统提示明确禁止，执行层也会拒绝模型幻觉出的 `spawn_subagent` 调用（三层防护） |
| 上下文隔离 | 子 Agent 只有全新的 `system + task` 两条消息，不继承父 Agent 的对话历史；父 Agent 只拿回子 Agent 的最终回答 |
| 步数预算 | 子 Agent 最多 `min(6, max(1, 父 Agent 的 max_steps))` 步工具调用；默认父 Agent `max_steps=8`，所以子 Agent 默认最多 6 步。子 Agent 的步数不占父 Agent 的步数 |
| 执行方式 | **顺序执行**，不是并发执行；3 个配额指一次顶层问答内累计最多 3 个，不是同时运行 3 个 |
| 失败影响 | 子 Agent 抛异常或没有返回非空回答时，变成父 Agent 的一次失败工具调用，父 Agent 循环继续，不会中断整次问答 |
| 模型与 Provider | 子 Agent 复用同一个 `provider` 实例（本项目即同一个 LLM 客户端和同一套查询工具），没有独立的模型配置或子 Agent 专属参数 |

补充：

- 空 `task`、非 JSON 对象参数会返回 `bad_args`，不占配额；参数不是合法 JSON 会在父循环解析阶段返回 `exec_error`，同样不会进入派发。
- 子 Agent 的工具调用、配额和完整内部步骤都不会出现在父 Agent 的 `steps` 里；父 Agent 的 `steps` 只记录调用 `spawn_subagent` 这一次。
- 没有基础工具的 Provider（如纯基线 `NoToolProvider`）会被自动关闭 subagent 能力，避免基线凭空多出工具。

---

## 3. 调用流程

```text
主 Agent run_agent(question, provider, max_steps=8)
  │
  ├─ 模型返回 tool_call: spawn_subagent(task="...")
  │
  ├─ 校验 task / 从 SubagentBudget 申请编号（1、2、3）
  │     └─ 配额用完 → 返回失败工具结果，不创建子 Agent
  │
  ├─ 发出 subagent_start
  ├─ 子 Agent: run_agent(task, provider, max_steps=min(6, ...), allow_subagents=False)
  │     ├─ 独立消息：[system, user(task)]
  │     ├─ 用三个查询工具循环，步数独立计算
  │     └─ 返回 final_answer
  │
  ├─ 发出 subagent_end，记录到父轨迹的 Trajectory.subagents
  └─ 把子 Agent 最终回答作为 tool 消息回填主 Agent
        └─ 主 Agent 核对来源与口径，继续查询或汇总最终答复
```

子 Agent 的内部过程事件会转换成带 `subagent` 编号的事件；父 Agent 不会把子 Agent 的中间查询消息拼进自己的上下文，只拿最终回答。

---

## 4. 怎么用

### 命令行

```powershell
python main.py "对比萤石网络与海康威视2024年的营业收入" --max-steps 8
python main.py "对比萤石网络与海康威视2024年的营业收入" --max-steps 8 --json
```

是否派发子 Agent 由模型根据问题自行决定；`--json` 输出完整轨迹，包含每个子 Agent 的任务、回答与内部轨迹。CLI 会实时打印子 Agent 的开始、工具调用、子步骤和结束。

### Python

```python
import asyncio

from harness.react import run_agent
from modes.function_call.runner import FunctionCallProvider, run

traj = asyncio.run(run("对比萤石网络与海康威视2024年的营业收入", max_steps=8))
data = traj.to_dict()

print(data["final_answer"])
print("子 Agent 数量:", data["subagent_count"])
for sub in data["subagents"]:
    print(sub["id"], sub["ok"], sub["task"], sub["answer"])

# 也可以直接调用底层循环
traj2 = asyncio.run(run_agent(
    "问题", FunctionCallProvider(), max_steps=8,
))

# 如不希望某个调用方允许派发子 Agent，可显式关闭
traj3 = asyncio.run(run_agent(
    "问题", FunctionCallProvider(), allow_subagents=False,
))
```

当前没有单独的 CLI/环境变量开关；关闭方式是在调用 `run_agent` 时传 `allow_subagents=False`（或由调用方使用自定义 Provider）。

### 网页

打开服务后进入第 ③ 页「Agent 选工具」提问。页面会在主 Agent 步骤下方按子 Agent 分块展示：

- 派发的任务；
- 每个子步骤的工具名、参数、观察结果、耗时与错误；
- 子 Agent 的最终回答或失败原因。

---

## 5. 轨迹与事件

### 父轨迹中的子 Agent 记录

`Trajectory.to_dict()` 新增 `subagent_count` 与 `subagents`：

```json
{
  "subagent_count": 1,
  "subagents": [
    {
      "id": 1,
      "task": "查萤石网络2024年营业收入，给出处",
      "answer": "……（最终回答）",
      "ok": true,
      "error_type": null,
      "latency_ms": 1234,
      "trajectory": {
        "question": "查萤石网络2024年营业收入，给出处",
        "steps": ["……子 Agent 自己的标准 Step 列表……"],
        "final_answer": "……",
        "subagent_count": 0
      }
    }
  ],
  "steps": [
    {
      "step": 1,
      "tool": "spawn_subagent",
      "args": {"task": "查萤石网络2024年营业收入，给出处"},
      "observation": "……子 Agent 的最终回答……",
      "ok": true,
      "error_type": null
    }
  ]
}
```

字段说明：

| 字段 | 含义 |
|---|---|
| `id` | 子 Agent 编号，从 1 开始，按被接受的派发顺序递增（通过校验且未超配额） |
| `task` | 传给子 Agent 的原始任务文本 |
| `answer` | 子 Agent 的最终回答；失败时为空字符串 |
| `ok` | 子 Agent 是否正常返回非空回答 |
| `error_type` | 子 Agent 失败类型：`exec_error` / `empty` / `null` |
| `latency_ms` | 子 Agent 从开始到结束的耗时 |
| `trajectory` | 子 Agent 的完整标准轨迹字典；子 Agent 抛异常时为 `null` |

父轨迹中 `spawn_subagent` 对应的 `Step.observation` 是子 Agent 的回答（失败时是错误说明），`Step.ok` 与子 Agent 的执行结果一致。第 4 次被配额拒绝的调用只作为父 Agent 的失败步骤出现，不会进入 `subagents`。

### SSE 事件

`POST /agent` 仍使用 SSE。子 Agent 相关事件：

| 事件 | 触发时机 | 关键字段 |
|---|---|---|
| `subagent_start` | 配额申请成功、子 Agent 开始前 | `subagent`、`task`、`max_steps`、`remaining`（申请后的剩余名额） |
| `subagent_tool_start` | 子 Agent 开始一次工具调用前 | `subagent`、`step`（数字）、`tool`、`args`、`raw_args` |
| `subagent_step` | 子 Agent 完成一步工具调用后 | `subagent`、`step`（子 Agent 的 `Step.to_dict()` 对象） |
| `subagent_end` | 子 Agent 结束（含失败） | `subagent`、`ok`、`answer`、`error_type`、`latency_ms`、`error`、`trajectory` |

主 Agent 自身的 `tool_start` / `step` 事件照常发出；`/agent` 的 `meta` 事件与 `/meta` 的工具列表中包含 `spawn_subagent`；`summary` 事件包含 `subagent_count`。

---

## 6. 代码结构与设计理由

| 位置 | 职责 |
|---|---|
| `harness/react.py:26-28` | 常量：`MAX_SUBAGENTS=3`、`SUBAGENT_MAX_STEPS=6`、`SUBAGENT_TOOL_NAME="spawn_subagent"` |
| `harness/react.py:72-95` | `SUBAGENT_TOOL_SPEC`：给模型看的工具 schema |
| `harness/react.py:98-108` | `_system_prompt`：主 Agent 与子 Agent 共用查询规则，仅角色与派发说明不同 |
| `harness/react.py:150-166` | `SubagentBudget`：一次顶层问答内的配额 |
| `harness/react.py:169-257` | `_spawn_subagent`：校验、占配额、运行子 Agent、记录结果、发事件 |
| `harness/react.py:260-396` | `run_agent`：顶层循环、工具注入、子 Agent 调用拦截 |
| `common/trajectory.py:34-68` | `Trajectory.subagents` 与 `to_dict()` 的子 Agent 字段 |
| `modes/function_call/runner.py:31-33` | `run()` 默认入口，沿用 `run_agent` 的 subagent 默认开启行为 |
| `main.py:40-58` | CLI 打印子 Agent 事件与统计 |
| `service/app.py:256-266`、`service/app.py:319-354` | `/meta` 工具文档与 `/agent` SSE 事件 |
| `service/static/index.html:858-891`、`service/static/index.html:953-963` | Agent 页的子 Agent 展示与事件处理 |
| `tests/test_subagents.py` | 纯逻辑测试（mock LLM，不调用真实接口） |

设计理由：

1. **不注册进 `tools/registry.py`**：subagent 是 Agent 编排能力，不是知识层查询工具。若注册进 registry，子 Agent 的 `registry.get_python_schema()` 也会看到它，只能靠过滤补救；放在顶层 `harness/react.py` 注入，子 Agent 天然拿不到。
2. **`allow_subagents=False` 的执行层拦截**：仅靠提示词和 schema 不够，模型可能输出一个不在清单里的工具名；在循环里显式拒绝 `spawn_subagent`，确保不可能递归派发。
3. **独立上下文**：子 Agent 只拿到 `task`，强制任务自包含，也避免把父 Agent 的长对话复制进子 Agent、白白消耗上下文。
4. **复用同一个循环和 Provider**：不需要另一套模型客户端或子 Agent 专用协议，测试也只需 mock LLM；代价是子 Agent 不能单独指定模型或温度。
5. **顺序执行**：现有循环对 `tool_calls` 逐条顺序处理，因此配额结构无需加锁，行为确定；但也意味着子 Agent 不会并行加速。

---

## 7. 当前限制

- **不是并行**：多个子 Agent 逐个顺序执行，总耗时是累加的。
- **只有一层**：子 Agent 不能再派发子 Agent；这是硬约束，不是模型提示。
- **不共享父对话**：子 Agent 看不到主 Agent 之前查过什么，所有必要背景都必须写进 `task`。
- **配额按次计算**：3 个上限只针对一次顶层 `run_agent`；不同请求各自重新计数，没有跨请求总量限制。
- **子 Agent 没有独立模型配置**：复用父 Agent 的 Provider / LLM 客户端。
- **仅内存轨迹**：子 Agent 轨迹随本次 `Trajectory` 返回，不落库、不跨进程保留。
- **硬编码上限**：数量和步数是 `harness/react.py` 中的常量，没有 CLI 参数或环境变量可调；要调整需改代码。
- **工具范围取决于 Provider**：标准 `FunctionCallProvider` 下子 Agent 可用三个查询工具；若调用方使用自定义 Provider，子 Agent 继承其基础工具，但仍然没有 `spawn_subagent`。

---

## 8. 测试

```powershell
python -m unittest discover -s tests -v
```

测试文件 `tests/test_subagents.py` 使用 mock LLM，不发起真实模型、检索、图谱或网络请求，覆盖：

- 主 Agent 派发子 Agent、独立上下文、仅回填最终回答；
- 一次问答最多 3 个子 Agent，第 4 次被拒绝且不产生新的 `subagent_start`；
- 子 Agent 幻觉调用 `spawn_subagent` 时被拒绝，子 Agent 仍可继续收尾；
- 子 Agent 抛异常转成父 Agent 的工具失败，父循环继续；
- 子 Agent 正常调用基础查询工具，且不占用父 Agent 步数；
- 空 `task`、非对象参数不消耗配额；
- `NoToolProvider` 基线不包含 `spawn_subagent`；
- `modes.function_call.runner.run` 入口正常工作。

单测验证的是控制流与配额逻辑，不验证真实模型是否愿意派发子 Agent；后者需要配置模型后端后实际运行观察。

---

## 9. 相关文档

- [README.md](README.md)：项目总览与快速开始
- [ARCHITECTURE.md](ARCHITECTURE.md)：整体架构，§3.7 说明了 subagent 不注册进 registry 的原因
- [USAGE_GUIDE.md](USAGE_GUIDE.md)：完整用法手册，§2.16 是 Agent 用法
- [modes/function_call/README.md](modes/function_call/README.md)：Function Call Provider 说明
