# 智能客服知识库助手 —— 自己设计工具，让大模型完成工具调用

> 课程作业：**Agent = Model + Harness**。
> 模型负责「想」（决定调什么工具、传什么参数），harness 负责把「决定」变成「动作」、
> 把动作结果送回去、把循环收住。
>
> 本方案的工具集是**自定义**的：围绕「智能客服知识库」场景设计 6 个工具，
> 其中 3 个直接复用 week8 文本匹配项目（`../code`）训练出的 BiEncoder 模型。

---

## 1. 一句话讲清做什么

用户问一句客服问题（比如「退款多久到账」），大模型**自己决定**：
先语义检索知识库 → 再按 id 读正文 → 引用原文作答；遇到解决不了/要投诉的，
**自己决定**建一张工单。整条轨迹（每一步调了什么工具、传了什么参数、拿回什么、
花了多久）都实时展示在前端。

判定「谁决定下一步」而不是「有没有用大模型」：这里的分支不在代码里写死，
是模型看着上一步结果当场决定 —— 这正是 Agent 与固定流程程序的区别。

```
Agent = Model(大模型) + Harness(工具 / 循环 / 轨迹)
```

## 2. 自己设计的工具（6 个）

| 工具 | 作用 | 依赖 | 考点 |
|---|---|---|---|
| `search_kb` | 在本地 FAQ 知识库做**语义检索**，返回最相近的前 N 条及分数 | **week8 训练模型** | 向量检索：知识库向量预计算一次，之后只编码 query |
| `get_kb_entry` | 按 id（FAQ-009）取条目**完整正文** | 本地数据 | 多步编排：先检索、再取正文 |
| `list_kb_categories` | 列出知识库**分类概览** | 本地数据 | 总览类问题不走检索 |
| `classify_intent` | 判断用户问题属于哪个**客服意图** | **week8 训练模型** | 分类路由：先定链路，再决定检索还是建单 |
| `merge_duplicates` | 一批反馈做**语义去重**，输出分组 + 待人工复核对 | **week8 训练模型** | 并查集传递闭包；双阈值「自动合并 / 人工复核」 |
| `create_ticket` | 创建客服**工单**并返回工单号 | 本地文件 | 写操作：参数从严校验，error 边界 |

三个「模型类」工具的底层，用的就是 week8 文本匹配项目训练产出的 checkpoint：

```
../code/outputs/checkpoints/biencoder_cosine_lcqmc_roberta_best.pt   # 默认
```

- 这是 **BiEncoder-cosine**（句向量 + 余弦）：只有「表示型」模型能**预先把知识库
  条目编码成向量**，检索时只编码 query —— 这是它能拿来做检索的根本原因，
  CrossEncoder 做不到。
- 模型结构参数（`pool` / `num_hidden_layers` / `max_length`）与**判定阈值**全部
  从 checkpoint 里读，不写死，保证「判定相似」的口径与训练一致。
- 换成金融域（BQ）或别的 checkpoint：设环境变量 `KB_MODEL_CKPT` 即可，不用改代码。

## 3. 目录结构

```
res/
├── main.py                     # 命令行入口：python main.py "问题" [--mode function_call|no_tools]
├── requirements.txt
├── common/
│   ├── llm_client.py           # OpenAI 兼容客户端（base_url/key/model 全走环境变量）
│   └── trajectory.py           # 统一轨迹格式（Step / Trajectory）
├── harness/
│   └── react.py                # ReAct 主循环 + 不给工具的对照组
├── tools/                      # 工具层
│   ├── matcher.py              # 加载并缓存 week8 训练的 BiEncoder（句向量编码）
│   ├── kb.py                   # search_kb / get_kb_entry / list_kb_categories
│   ├── intent.py               # classify_intent
│   ├── dedupe.py               # merge_duplicates
│   ├── ticket.py               # create_ticket
│   ├── messages.py             # 工具返回消息构造器（ok / empty / fail / param）
│   └── registry.py             # 一处定义 schema + dispatch
├── data/
│   ├── faq.json                # 自建知识库：6 分类 / 22 条 FAQ
│   └── intents.json            # 7 个客服意图及其标准问法
├── service/
│   ├── app.py                  # FastAPI + SSE 逐步推送轨迹
│   └── static/index.html       # 单文件前端，无 CDN、离线可用
├── eval/
│   ├── cases.json              # 10 条测试用例（L1–L4）
│   └── run_eval.py             # 逐题跑 + 规则判分 + 出报告
└── outputs/                    # 运行产物：eval 报告、工单文件
```

## 4. 快速开始

在 `res/` 目录下执行。大模型走 OpenAI 兼容接口，默认 DeepSeek：

```powershell
# 1) 配置大模型 Key（二选一）
$env:DEEPSEEK_API_KEY = "sk-xxxx"
# 或 $env:LLM_API_KEY = "sk-xxxx"
# 可选：$env:LLM_BASE_URL = "https://api.deepseek.com"；$env:LLM_MODEL = "deepseek-v4-flash"

# 2) 装依赖（本地已有 torch/transformers 可跳过后两项）
pip install -r requirements.txt

# 3) 命令行跑一次
python main.py "退款一般多久能到账？"
python main.py "我忘记密码了怎么办" --mode no_tools   # 对照组：不给工具

# 4) 启动前端（浏览器打开 http://127.0.0.1:8000）
python -m uvicorn service.app:app --host 127.0.0.1 --port 8000

# 5) 跑评测，报告写入 outputs/eval/
python eval/run_eval.py
```

模型加载路径：`tools/matcher.py` 会自动定位到 `../code/common/model.py` 与
`../code/outputs/checkpoints/`，无需手动配置。

## 5. 关键设计取舍

**① 工具返回值就是提示词。** `tools/messages.py` 的四条硬规则：
错误消息三要素齐全（发生了什么 / 为什么 / 下一步）、「查不到」与「接口坏了」严格
分开、成功消息带来源与时间、长列表截断交代总数。这些直接决定模型下一步是
「换个问法」还是「原样重试」还是「开始编」。

**② 模型类工具一律懒加载 + 进程内缓存。** 句向量模型只在第一次用到时加载，
知识库向量只编码一次 —— 既避免重复加载权重造成的性能抖动，也是 BiEncoder
能做检索的前提。torch / transformers 都在函数内 import，缺依赖时只让**这一个**
工具报可操作的错误，不会把整个工具包带崩。

**③ 循环只有一条实现。** `harness/react.py` 不认识具体工具，只认
`ToolProvider` 协议的两个方法（`openai_tools()` / `call()`）。加工具、换模型
都不用动循环和前端。

**④ 写操作从严校验。** `create_ticket` 的参数（摘要非空、优先级只接受
低/中/高）先校验再落盘，宁可拒绝也不写出半成品 —— 写错一次就是一条脏数据。

**⑤ 失败是确定的。** 每个工具永远返回结构化结果、绝不抛异常穿透循环；
失败被归类成 `exec_error / empty / timeout`，前端据此上色、评测据此统计。

## 6. 评测

10 条用例分四级，规则判分（不引 LLM 当裁判）：

| 级别 | 含义 | 例 |
|---|---|---|
| L1 | 单工具 · 选对工具 | 「退款多久到账」→ `search_kb` |
| L2 | 多步 · 编排 | 「忘记密码怎么办」→ 检索 + 取正文 |
| L3 | 写操作 / 边界 | 建工单；读一个不存在的条目 id |
| L4 | 拒答 / 越界 | 问股价预测、问 CEO 私人手机号 |

判分检查三件事：**工具选择**（该用的用了没 / 禁用的用了没）、**关键信息**（答案里
有没有该有的原文字段）、**禁用表述**（有没有出现不该有的倾向性表述）。
报告写入 `outputs/eval/report_*.json|md`，含总分、分级通过率、平均步数、逐步说明。

## 7. 和参考答案（`../output`）的关系

参考实现讲解的核心结构被完整沿用：统一轨迹、ReAct 单循环、消息即提示词、
失败态有限枚举、SSE 逐步前端。本方案的不同在于：

- **工具集是自己设计的**（客服知识库场景），不是参考答案的投研六工具；
- **三种接入方式收敛为一种**（Function Call）＋一个「不给工具」对照组 ——
  把力气花在「工具怎么设计」而不是「工具怎么接」；
- 数据源改为**完全离线自建**（FAQ / 意图 / 工单），不依赖任何外部网页接口，
  演示稳定可复现。
