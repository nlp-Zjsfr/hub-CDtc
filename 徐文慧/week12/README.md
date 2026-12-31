# 第 12 周作业：在 harness 中派发子代理

> 自己写一套最小 harness（主循环 + 子代理派发），把课件「04 · 子代理」的六个问题逐条做成可配置、可验证的实现：
> **初始上下文 · 生命周期 · 预算与深度 · 工具与权限 · 产出 · 隔离。**

演示任务用第 12 周的年报切片（太极股份 / 海康威视 2023–2024，4 份、571 块）与本地图谱：
主代理把「查某公司某年某行项目」拆给子代理并行去查，**子代理只把结论和出处交回来**，中间过程留在它自己的循环里。

## 怎么跑

```powershell
cd week12-开源Harness对比\homework_subagent
pip install -r requirements.txt        # openai>=1.40（其余全是标准库）

# 1. 不花 Key：离线脚本模型跑全套断言（54 项）
python selftest.py
#   等价写法： python demo.py --selftest

# 2. 离线跑一遍默认题（主代理派 2 个子代理，逐事件打印）
python demo.py
python demo.py --json                  # 打印整份记录，也写到 outputs/logs/subagent_run.json

# 3. 配真模型（Key 只放环境变量）
$env:LLM_API_KEY   = "sk-xxxx"
$env:LLM_BASE_URL  = "https://api.deepseek.com"   # 可省略
$env:LLM_MODEL     = "deepseek-v4-flash"          # 可省略
python demo.py --live
python demo.py --live --quiet                     # 只看最终答案
```

## 「子代理六问」在这份作业里怎么做的

| 课件问题 | 本作业的实现 | 在哪一行 / 怎么验 |
|---|---|---|
| **初始上下文** | `blank`（默认）：空白对话，只给 `task` 里那段任务说明；`fork`：把父级「已完成的轮次」原样放在子代理 messages 前面（带 `tool_calls` / `tool_call_id` 整段搬，不挑着搬） | `agent.run_subagent` / `_completed_only`；selftest 第 1 组 8 项 |
| **生命周期** | 异步：`delegate_task` 立刻回执「已启动 tm-xxxxxx」，不傻等；干完把结论以**新的一轮**（`user` 消息）送回来，不插在说到一半的话中间；需要时 `wait_subagent` 才阻塞；`check_subagent` 只查进度 | `agent.run_agent` 循环开头「收完成通知」；selftest 第 2 组 6 项 |
| **预算与深度** | `Policy.max_depth`（0=禁止派 / 1=只能一层 / 2=可再派一层）、`max_concurrent`、子代理自己的 `max_steps`（用尽后一次「只准说话」的收尾）、墙钟 `timeout_s` | `_validate_delegation`、`_launch`、`run_subagent` 顶部 `deadline`；selftest 第 3 组 10 项 |
| **工具与权限** | 子代理只拿 `tools` 列明的工具，且必须是父级可用工具的子集；派发类 / 提问类永远禁给（`forbidden_for_sub`）；越权调用回一条「子代理没有工具 X」的 `denied` 观察，不崩循环 | `_validate_delegation` 的 `denied` 分支、`run_subagent` 里 `name not in allowed`；selftest 第 4 组 3 项 |
| **产出** | `text`：一段带出处的结论；`json`：按 `output_schema` 校验（required / properties 类型），不合格**只补写一遍**，再不合格判 `failed`；父代理拿到的只有结论，没有子代理的中间步骤 | `_check_schema`、`_parse_json_text`、`run_subagent` JSON 分支；selftest 第 5 组 8 项 |
| **隔离** | `thread`：同进程线程（共用进程内票据板 `TicketBoard`）；`subprocess`：另起解释器进程 `worker.py` + 独立临时工作目录，stdin/stdout 走 JSON；子代理抛异常只记 `failed` 并发一条失败通知，不连累父代理 | `_launch`、`_run_in_subprocess`、`worker.py`；selftest 第 6 组 8 项 |

## 对照实验（同题四种配置）

| 命令 | 实测看到什么 |
|---|---|
| `python demo.py --live` | 主代理派 2 个 JSON 产出子代理 → 两次 `wait_subagent` → 两次 `calculate` 算倍数/百分点 → 最终稿带页码。实测 12.6s、2 个子代理各 2 步、主代理 6 步；子代理 1 次 schema 补写（模型把 `year` 写成数字，补写一遍改回字符串）。留档 `outputs/logs/live_default.json` |
| `python demo.py --live --isolation subprocess` | 同上，两个子代理跑在独立解释器进程，各 2 步、0 次补写。实测 15.8s。留档 `outputs/logs/live_subprocess.json` |
| `python demo.py --live --concurrent 1` | 第 2 个派发被拒：「未派发：同时最多 1 个子代理在跑」→ 主代理改 `wait_subagent` 等通知 → 再派下一个，最终 3 个子代理（1 个 failed、2 个 done）。留档 `outputs/logs/live_concurrent1.json` |
| `python demo.py --no-delegation` / `--depth 0` | 单代理对照：父级工具清单里没有 `delegate_task`，0 个子代理 |

顺带发现的坑（都出现在真模型实测里）：
- **schema 太严会打死子代理**：`live_concurrent1.json` 里那个 `failed` 的子代理，是模型把 `year` 写成数字 `2024` 而不是字符串 `"2024"`；校验按 `properties.year.type=string` 判不合格，补写一次仍是数字 → 判 `failed`。
  这是设计如此（产出必须按 schema 交），但也提醒：`output_schema` 里能用 `any` 就别卡 `string`/`number`。
- **并发拒绝后模型会想再派**：`delegate_task` 被拒后模型可能反复重试，所以 `wait_subagent` 这条路径必须存在且被提示词鼓励；
  同理父代理的「步数用尽收尾」在真模型下会救场（`live_concurrent1` 主代理用了 9 步仍正常收尾）。

离线脚本模型（`llm_client.make_offline_llm`）不是 mock：它读 `system` / `task` / 工具结果，按固定规则决定调哪个工具，
返回形如真模型的 `message + tool_calls`，所以循环、派发、收通知、校验全部走真实路径，只是不联网。
它跑出来的数字与真模型一致（都来自 `lookup_item` 查同一份切片：7,836,223,365.82 / 92,495,525,118.30 / 7.53% / 12.83%）。

## 文件

```
homework_subagent/
├── agent.py        Harness：Policy（笼子）、run_agent（主循环）、run_subagent（子代理循环）、_delegate（派发）、_run_in_subprocess
├── subagent.py     SubagentSpec / SubagentRun / TicketBoard（台账：登记、状态机、完成通知只领一次）
├── tools.py        研究工具：search_report / lookup_item / calculate / query_graph + 派发类工具 schema
├── llm_client.py   OpenAI 兼容 chat()（环境变量）+ make_offline_llm() 离线脚本模型
├── worker.py       subprocess 隔离用：stdin JSON → 跑子代理循环 → stdout JSON
├── corpus.py       年报切片检索 / 图谱一跳 / 行项目精确取数（取自周课示例，只改了一行 import）
├── paths.py        路径集中从这里取
├── selftest.py     离线自测 54 项（六问逐条断言）
├── demo.py         命令行入口
├── data/           年报切片 4 份（571 块）+ 本地图谱（26 节点、110 边）
├── outputs/logs/   subagent_run.json（最近一次）、live_default.json（真模型默认题跑出来的留档）
├── requirements.txt
└── README.md
```

## 交作业注意

- 不要交 API Key；Key 只走环境变量。`data/` 是本课示例语料，随作业带上才能跑。
- 真模型模式走任意 OpenAI 兼容服务：换服务只改 `LLM_BASE_URL` / `LLM_MODEL`。
  本机在公司网里 `api.deepseek.com` 域名解析不到（公司 DNS 不认），所以本次真模型验证用的是公司网关 `https://newapi.app.bosch.com/v1` + `deepseek-v4.1-flash`；你在能通外网的机器上用官方地址即可。
- `outputs/logs/subagent_run.json` 每次运行覆盖；想看留档就看 `live_default.json`。
