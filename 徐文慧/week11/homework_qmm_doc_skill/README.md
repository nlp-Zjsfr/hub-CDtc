# 第 11 周作业：QMM 文档口径速查 Skill

> 自己做一份会反复用到的 skill，再用一套 harness 按「索引常驻、正文按需」加载它。

日常查 QMM 口径时，同一条规则经常同时出现在 PRD、Tech Spec、客户沟通版和 Open Questions 里。这份作业把「先定位模块 → 搜文档 → 读原文 → 按冲突规则取舍 → 给出处」写成 skill，让 Agent 每次按同一套流程做。

## 怎么跑

```powershell
cd week11-记忆与技能\homework_qmm_doc_skill
pip install -r requirements.txt

# 1. 不花 Key：技能命中 + 文档工具
python demo.py --selftest

# 2. 配模型（Key 只放环境变量）
$env:LLM_API_KEY  = "sk-xxxx"
$env:LLM_BASE_URL = "https://api.deepseek.com"   # 可省略
$env:LLM_MODEL    = "deepseek-flash"             # 可省略

# 3. 用脱敏样例跑通
python demo.py --sample "Defect Close Rate 的现行口径是什么？"
python demo.py --sample --compare "Defect Close Rate 的现行口径是什么？"

# 4. 自己平时用：指向本机文档仓
$env:QMM_DOC_ROOT = "C:\CursorProjects\QMM\doc"
python demo.py --real "EPA2 PR One Pass Rate 的分子分母是什么？"
```

`--compare` 会先关 skill、再开 skill，方便看加载正文前后，回答有没有按步骤给出处、有没有把客户沟通版当成现行口径。

## 设计要点

1. **Skill 是 `qmm_doc_lookup`**：`when_to_use` 给模型看，`triggers` 给规则匹配。命中「口径 / 分子 / PRD / KPI」等词后才加载正文。
2. **Harness 做三件事**：常驻技能索引、按问题决定是否加载正文、跑 Function Call 循环。
3. **工具只读文档**：`search_doc` 定位，`read_doc` 读原文，`read_skill_ref` 按需取冲突规则和模块表。
4. **作业包不附带真实业务文档**。自测用 `sample_docs/`；本机真实 `doc/` 只通过 `QMM_DOC_ROOT` 读取，不拷进作业目录。

## 文件

```
homework_qmm_doc_skill/
├── skills/qmm_doc_lookup/
│   ├── SKILL.md
│   └── references/
│       ├── module_map.md
│       └── conflict_rules.md
├── sample_docs/          # 脱敏样例，含一份故意写旧口径的客户沟通版
├── skill_registry.py     # 索引 / 触发 / 加载正文
├── doc_tools.py          # search_doc / read_doc / read_skill_ref
├── registry.py
├── agent.py              # harness：技能加载 + ReAct 循环
├── llm_client.py
├── demo.py
└── requirements.txt
```

## 交作业

交整个 `homework_qmm_doc_skill/`。不要交 API Key，也不要交真实 `doc/` 原文。
