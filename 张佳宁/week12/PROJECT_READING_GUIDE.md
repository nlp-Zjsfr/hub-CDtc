# Week 12 全链路项目阅读文档：从 0 到 1 彻底掌握 Agent + RAG + Skill + Subagent

> 这份文档专为**从头到尾彻底理清整个 Agent 工程链路**而写。不光讲 Subagent，而是把 **离线入库 → 双路 RAG 与精排 → Skill 渐进式披露 → 主 Agent 主循环 → Subagent 隔离委派 → SSE 流式前端** 全部串成一条线，读完后你可以脱离任何框架（无需 LangChain）独立写出工业级多智能体系统。

---

## 一、 全局视角：为什么不用 LangChain？

本项目直接使用 **原生 Python + OpenAI SDK（兼容 DeepSeek）** 实现，没有任何黑盒框架封装。好处是：
- **每一行消息协议（`system` / `user` / `assistant.tool_calls` / `tool`）都清晰可见**；
- 出现幻觉、死循环、上下文爆炸时，一眼就能定位到具体哪一行代码；
- 理解了这套原生实现，以后再用 LangGraph / AutoGen / CrewAI 只是在换一层语法糖。

### 课程 4 周架构演进脉络

| 周次 | 核心新增能力 | 解决了什么问题 |
|---|---|---|
| **Week 09** | `Model + Harness`（工具层 + ReAct 循环 + 三种接入） | 让大模型从「只会说」变成「能查行情/新闻、能调用往期模型」 |
| **Week 10** | 本地 RAG（分块 + 双路召回 + RRF + BGE 精排）+ 联网搜索 | 解决大模型「不知道私有文档/最新政策、容易编造数字」 |
| **Week 11** | `Skill` 渐进式披露 + 任意本地路径入库提纲 | 让 Agent 能按标准 `SKILL.md` 规范动态加载技能，而不塞爆 Prompt |
| **Week 12（本周）** | **`Subagent` 多智能体委派与上下文隔离** | 解决复杂任务下「主 Agent 上下文被海量检索原文污染、单一 Prompt 兼顾不了深挖/出题/审校」的问题 |

---

## 二、 端到端全链路架构图

为了避免所有箭头挤在一张图里，拆成 **「图 1：离线/动态入库」** 和 **「图 2：在线主 Agent + Subagent 时序闭环」** 两张图来看，一目了然：

### 图 1：离线 / 动态入库流水线（数据怎么变成可检索的知识库）

```mermaid
flowchart LR
    A["本地复习资料<br/>.pptx / .md / .txt<br/>.json / .pdf / .docx"]
    B["提取与清洗<br/>pipeline/ingestor.py<br/>去噪 · 修断字 · 保留标题"]
    C["层级语义分块<br/>注入 笔记+章节面包屑"]
    D["全局知识大纲<br/>data/outline.md"]
    E["分块文件<br/>data/chunks/chunks.json<br/>(786 条)"]
    F["向量缓存<br/>bge-small-zh-v1.5<br/>chunk_embeddings.npz"]

    A --> B
    B --> C --> E --> F
    B --> D
```

### 图 2：在线多智能体协作时序图（问一个问题后，内部到底发生了什么）

```mermaid
sequenceDiagram
    actor User as 用户 / 浏览器前端
    participant App as service/app.py<br/>(FastAPI + SSE)
    participant Main as 主 Agent<br/>(harness/runner.py)
    participant Skill as Skill 加载器<br/>(skill_loader.py)
    participant Sub as Subagent<br/>(独立隔离上下文)
    participant RAG as 本地 RAG<br/>(双路RRF + BGE精排)

    User->>App: 提交问题（可选指定 Skill）
    App->>Main: 启动主循环（携带大纲规范 + Skill/Subagent 目录）

    opt 需要按某个 Skill 规范生成
        Main->>Skill: 1. load_skill(skill_name)
        Skill-->>Main: 返回完整 SKILL.md 指令
    end

    opt 简单单点问题（主 Agent 自己查）
        Main->>RAG: 2a. search_review_notes(query)
        RAG-->>Main: 返回 Top-4 精排片段（含页码/章节）
    end

    opt 复杂任务 / 出题 / 审校（委派 Subagent）
        Main->>Sub: 2b. delegate_to_subagent(agent_name, task)
        Note over Sub: 创建全新的 sub_messages<br/>只开放只读工具白名单
        loop 最多 4~5 步
            Sub->>RAG: search_review_notes(多角度改写词)
            RAG-->>Sub: 返回原文片段（仅留在 Subagent 内部）
        end
        Sub-->>Main: 仅返回精炼「证据包 / 题库 / 审校意见」
        Sub--)App: 实时推送紫色嵌套子步骤事件
    end

    Main->>App: 3. 整合结果，输出带来源的最终回答
    Main--)App: 追加写入 study_history.jsonl
    App-->>User: 流式渲染最终回复与完整轨迹
```

> **看懂图 2 的关键**：Subagent 中间查出来的几千字原文**全部停留在 `Sub` 内部消化**，只有浓缩后的结论箭头指回 `Main`，这就是「**上下文隔离**」的直观含义。

---

## 三、 逐模块精读（按数据流顺序）

### 第 1 站：`config.py` —— 统一配置与本地模型自动发现
- **读取环境变量**：优先 `python-dotenv`，未安装时自动走内置轻量 `.env` 解析，读取 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_CHAT_MODEL`。
- **路径管理**：集中定义 `NOTES_DIR`（默认 `/Users/huifeidexitieshi/Documents/Agent_study/学习文档汇总`）、`CHUNKS_FILE`、`INDEX_DIR`、`SKILLS_DIR`、`OUTPUTS_DIR`。
- **本地模型离线解析** `resolve_local_model()`：从 `BASE_DIR` 向上逐级查找 `pretrain_models/`，自动命中 `bge-small-zh-v1.5`（向量召回）和 `bge-reranker-base`（Cross-Encoder 精排），实现**纯离线 + Apple Silicon MPS GPU 加速**。

---

### 第 2 站：`pipeline/ingestor.py` —— 从原始文档到分块与大纲
这一层解决 RAG 的第一条铁律：**“垃圾进、垃圾出，先读对、再切好。”**

1. **多格式提取** `extract_text_from_file()`：
   - `.md / .txt / .json`：直接读取；
   - `.pptx`：内置零依赖 `_extract_pptx_text()`，用 Python 原生 `zipfile + xml` 解析 `ppt/slides/slide*.xml`，按 `## 第X页 标题` 输出结构化 Markdown；
   - `.pdf / .docx`：若安装 `pymupdf` / `python-docx` 自动启用。
2. **清洗修复** `clean_text()`：统一换行符、全角空格、修复跨行断裂数字与单位（如 `5\n%` → `5%`）。
3. **带面包屑的层级语义分块** `split_with_breadcrumbs()`：
   - 先按 `# / ##` 或 `第X章 / 第X条` 切分；
   - 维护父级标题 `h1 > h2`，确保每条分块开头都带有 `【笔记：xxx | 章节：xxx | 文件：xxx】` 前缀（否则单独拿出一段文字，模型不知道它属于哪一节课、哪一页）；
   - 超长段落按句末标点（`。！？；`）切分并保留 1 句重叠，避免拦腰截断句子。
4. **自动提炼全局大纲** `extract_doc_outline()`：输出 `data/outline.md`（给人看 + 喂给主 Agent 把握全局结构）与 `data/outline.json`（给前端渲染）。

---

### 第 3 站：`rag/retriever.py` + `rag/reranker.py` —— 两阶段检索（海选 + 终面）

**为什么一定要分两步？** 速度和精度的最优平衡：
- **第 1 步：双路召回 + RRF 融合（`retriever.py`，毫秒级海选 Top-8）**
  - **语义路（Bi-Encoder，`bge-small-zh-v1.5`）**：文档向量提前离线算好缓存在 `data/index/chunk_embeddings.npz`。提问时只需编码 1 次问题向量做矩阵点积，擅长理解口语改写与同义词。
  - **关键词路（2-gram / TF-IDF）**：擅长精确词面匹配（如 `RRF`、`CRF`、`5%`）。
  - **RRF 排名融合公式**：
    $$\text{Score}(d) = \frac{1}{k + \text{rank}_{\text{dense}}(d)} + \frac{1}{k + \text{rank}_{\text{keyword}}(d)} \quad (k=60)$$
    用「排名」而不是「原始分数」融合，彻底免除两路量纲不同的调权难题。
  - 支持 `reload()`：在前端切换新的笔记目录后热刷新索引，无需重启服务。
- **第 2 步：精排（`reranker.py`，约 200ms 终面 Top-4）**
  - 使用本地 `bge-reranker-base`（**Cross-Encoder**），把 `(问题, 候选片段)` 拼在一起做逐字交叉注意力打分，能一眼识别“答非所问”，把真正回答问题的条款拉到 Top-1。
  - 如果换到没有本地模型的机器，自动降级为 DeepSeek API 打分。

---

### 第 4 站：`harness/skill_loader.py` —— Skill 渐进式披露（Progressive Disclosure）

如果把 10 个技能的完整操作手册全塞进 System Prompt，不仅狂吃 Token，还会稀释大模型注意力。Skill 机制用两步优雅解决：
1. **启动时（只读目录）**：`format_skills_prompt()` 扫描 `skills/*/SKILL.md`，用轻量正则解析顶部 YAML frontmatter，**只把 `name` 和 `description`** 注入主 Agent 的 System Prompt。
2. **运行时（按需加载）**：只有当大模型判断用户任务匹配某个 Skill 的 `description` 时，才主动调用 `load_skill(skill_name)` 工具，把完整 `SKILL.md` 正文读进当前对话并严格照做。

---

### 第 5 站：`harness/subagents.py` —— Subagent 核心设计（Week 12 重点）

#### 1. 什么时候该用 Subagent，而不是主 Agent 自己调工具？
- **主 Agent 自己调工具**：适合简单单点问题（如“什么是 RRF？”），调 1 次 `search_review_notes` 就能答完，没必要多一层开销。
- **委派给 Subagent**：适合**高复杂度、多轮检索、角色分工明确**的任务：
  - `research_subagent`（知识库深挖研究员）：主动拆分 2~3 组关键词多轮检索、跨周对比概念，收回精炼证据包；
  - `quiz_subagent`（自测出题与解析专家）：基于课件原文设计带参考答案和出处的测试题；
  - `reviewer_subagent`（事实核验与查漏审校员）：对照原文抽查关键结论，揪出无依据表述和遗漏考点。

#### 2. Subagent 的 3 个核心工程约束（代码里全部落地）
1. **上下文隔离（Context Isolation）**：
   `run_subagent()` 内部创建了一个**全新的 `sub_messages = [...]` 列表**。Subagent 内部可能调了 4 次 RAG、读了 8000 字原文，但这些“草稿纸”用完即丢，**只有最终浓缩出来的 `summary` 会返回给主 Agent**。
2. **最小权限工具集（Least Privilege）**：
   每个 Subagent 都有 `allowed_tools = ("get_knowledge_outline", "search_review_notes")`，**不包含 `save_study_output` 也不包含 `delegate_to_subagent`**——既防止越权改写文件，也从根源杜绝 Subagent 无限递归套娃。
3. **独立的步数预算与 Token 记账**：
   每个 Subagent 有自己的 `max_steps`（4~5 步）；步数耗尽时会触发一次不带工具的收尾汇总；它消耗的 Token 会累加回主 Agent 的 `total_tokens`，方便成本观测。

---

### 第 6 站：`harness/runner.py` + `harness/tools.py` —— 主 Agent 的心脏

主循环（`StudySkillHarness.run()`）的本质就是一个**最多循环 `max_steps` 轮的 `for` 循环**：

1. **拼装 System Prompt**：把 `BASE_SYSTEM_PROMPT` + `format_skills_prompt()` + `format_subagents_prompt()` 合在一起（受 `enable_skills` / `enable_subagents` 开关控制，关掉时连对应的工具 Schema 也会从 `tools` 里移除）。
2. **请求大模型**：`client.chat.completions.create(..., tools=tools, tool_choice="auto")`。
3. **判断是否收尾**：
   - 如果 `msg.tool_calls` **为空** → 模型认为证据已足够，把 `msg.content` 写入 `study_history.jsonl` 并返回最终答案。
   - 如果 `msg.tool_calls` **不为空** →
     1. **先把整条 `assistant` 消息（含 `tool_calls`）原样追加进 `messages`**（顺序错会报 400）；
     2. 逐个执行工具：如果是 `delegate_to_subagent`，则调用 `run_subagent(..., emit=emit)` 启动嵌套子循环；
     3. 把工具结果以 `{"role": "tool", "tool_call_id": tc.id, "content": json_str}` 追加进 `messages`，进入下一轮。
4. **兜底收尾**：如果 `max_steps` 用完了还没收尾，再补一次不带 `tools` 的请求，强制模型基于已有证据总结输出，绝不浪费前面查到的结果。

---

### 第 7 站：`service/app.py` + `service/static/index.html` —— 实时流式可视化

Agent 往往需要 5~15 秒才跑完，如果等全部结束再一次性返回 JSON，用户只能盯着白屏干等。
所以这里用 **独立后台线程 + `asyncio.Queue` + SSE（Server-Sent Events）**：
- `runner.py` 和 `subagents.py` 每走一步就调用 `emit(event)`；
- 事件类型包含主链路（`stage` / `tool_start` / `tool_result` / `final`）和**嵌套子链路**（`subagent_start` / `subagent_tool_start` / `subagent_tool_result` / `subagent_end`）；
- 前端收到 `subagent_*` 事件后，会在主步骤卡片内部**动态渲染紫色缩进子步骤列表**，你可以亲眼看到主 Agent 把任务派给谁、Subagent 内部查了几次知识库、最后带回了什么精炼报告。

---

## 四、 一个真实复杂问题的完整执行轨迹示例

**用户提问**：
> 「请深度对比 Week09 的 Agent、Week10 的 RAG 与 Week11 的 Skill 各自解决什么核心问题，并出 3 道带答案和出处的自测题。」

**实际运行链路**：
1. **主 Agent 第 1 轮**：查看 `outline.md`（或直接决策）→ 发现任务同时包含「跨周深度对比」和「出题」，决定并行委派两个 Subagent：
   - **主步骤 1**：`delegate_to_subagent(agent_name="research_subagent", task="对比 Week09 Agent、Week10 RAG、Week11 Skill 的核心问题与设计差异")`
     - *Subagent 独立上下文* → 连续调 `search_review_notes` 查 Week09 / Week10 / Week11 三份课件 → 浓缩成带页码出处的对比证据包返回主 Agent。
   - **主步骤 2**：`delegate_to_subagent(agent_name="quiz_subagent", task="基于 Week09/10/11 课件设计 3 道自测题并附答案与出处")`
     - *Subagent 独立上下文* → 查相关原文 → 生成 3 道题 + 答案 + 来源返回主 Agent。
2. **主 Agent 第 2 轮**：（如果用户选了 Skill）确认已遵循 `SKILL.md` 格式要求，把两个 Subagent 收回的精炼结果整合排版成最终回复，写日志并推送到前端。

---

## 五、 运行方式与对照实验（交作业加分项）

```bash
conda activate py312
cd /Users/huifeidexitieshi/Documents/Agent_study/home-work/hub-CDtc/张佳宁/week12

# 1. 查看已发现的 Skill 和已挂载的 Subagent
python main.py --list-skills
python main.py --list-subagents

# 2. 配置 DeepSeek API Key
export DEEPSEEK_API_KEY="你的API_KEY"

# 3. 命令行完整模式（Skill + Subagent 全开）
python main.py "请深度对比 Week09 的 Agent、Week10 的 RAG 与 Week11 的 Skill，并出 3 道带答案和出处的自测题"

# 4. 对照实验：禁用 Subagent，观察主 Agent 自己单扛多轮检索时的上下文/步数差异
python main.py "请深度对比 Week09 的 Agent、Week10 的 RAG 与 Week11 的 Skill，并出 3 道带答案和出处的自测题" --no-subagents

# 5. 启动可视化工作台（支持局域网访问）
python service/app.py
# 本机打开 http://127.0.0.1:8024
```
