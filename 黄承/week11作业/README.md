# Week 11 作业：用 PDF 简历做一场技术模拟面试

目标：把「怎么面试」写成可复用的 Skill，用一个**能调用大模型**的 harness 把它跑起来——
harness 负责读 PDF、拼上下文、执行工具循环；面试方法全在 Skill 里。

改自 `week11-记忆与技能/code` 的 harness（`harness/react.py`、`harness/context.py`、
`common/llm_client.py`、`skills/registry.py` 都源自那里），按本作业做了裁剪与换域。

技能按来源项目 `Hazenix/interview-prep-skills` 的约定组织（`SKILL.md` + `references/` +
正文里的「按需加载规则」表），本作业内置两份：

| 技能 | 面向 | 什么时候用 |
| --- | --- | --- |
| `resume-interviewer` | 通用技术岗 | 按简历做常规逐轮模拟面试 |
| `nlp-interview-simulator` | NLP / 算法岗 | 深挖 Transformer、微调、检索增强、序列标注与实验评估 |

## 快速开始

在 `week11作业` 目录打开 PowerShell，Python 3.11+：

```powershell
python -m pip install -r requirements.txt
$env:LLM_API_KEY = $env:DEEPSEEK_API_KEY      # 或直接设置 LLM_API_KEY
python interview.py --verbose                 # 用示例简历 + 预置回答跑一遍（通用岗）
python interview.py --resume D:\简历\我的简历.pdf --interactive
```

跑 NLP 岗面试（换成 NLP 技能，并按目标岗位 JD 对题）：

```powershell
python interview.py --skill nlp-interview-simulator `
  --resume examples\sample_nlp.pdf --jd examples\nlp-jd.md `
  --answers examples\answers_nlp.json --output examples\session_nlp.json --verbose
```

模型与网关全部走环境变量（见 `common/llm_client.py`）：`LLM_API_KEY` / `LLM_BASE_URL` /
`LLM_MODEL`（默认 `deepseek-chat`）。任何 OpenAI 兼容网关都能直接换。

常用参数：`--skill`（用哪份技能，默认 `resume-interviewer`）、`--jd`（目标岗位 JD 文本，
给了就按它对题）、`--rounds`、`--answers`、`--output`、`--interactive`、`--verbose`。

## 技能与 harness 的分工

| 层 | 谁负责 | 放在哪 |
| --- | --- | --- |
| 面试方法（分轮顺序、追问口径、输出格式、自检） | Skill | `.trae/skills/<技能名>/SKILL.md` |
| 题源 / 评分量表 / 面试官风格（按需加载） | Skill 引用文件 | `.trae/skills/<技能名>/references/*.md` |
| 发现技能、把索引常驻进 system | harness | `skills/registry.py` |
| 读 PDF 简历、按页返回 | 工具 | `tools/resume_reader.py` |
| 工具 schema 与执行 | 工具 | `tools/registry.py` |
| 问模型 → 执行工具 → 回填 → 再问 | harness | `harness/react.py` |
| 每轮放什么进窗口（技能索引/历史） | harness | `harness/context.py` |

## 渐进式披露（本讲的三层，在代码里的落点）

1. **索引层**：`skills.registry.index_block()` 把 `name + description + when_to_use` 拼进
   system，每个技能一行、几十 token，每轮都付。运行开头会把它打印出来。
2. **正文层**：只有模型判断需要时才调 `load_skill("<技能名>")` 取回正文。
   和课上版本的差别是——这里没有关键词规则，选哪个技能、要不要读，整个交给模型。
3. **引用层**：正文里有一张「按需加载规则」表，写明哪份文件在哪个时机读；模型按它调
   `read_skill_file` 按需取回知识库 / 评分量表 / 题库，而不是开场一次性读完。
   路径相对技能目录解析，并限制在**技能根目录内**：`references/x.md` 读本技能的文件，
   `../<另一个技能>/references/x.md` 跨技能借一份；`../` 越界会被拒绝。

`read_resume` 是事实来源，`load_skill` 是流程来源，`read_skill_file` 是细节来源；
三个工具的 description 里都写清了各自的边界，模型据此决定调哪一个。

## 一次运行发生了什么

1. harness 读简历、注入技能索引，把「开始面试」交给循环；
2. 模型先调 `load_skill` 取面试流程，再调 `read_resume` 读简历原文（带页码），
   并按技能里「按需加载规则」表读完 `references/interviewer-styles.md` 定风格；
3. 模型按技能的第 1 轮提问；harness 把候选人的回答接成下一条 user 消息；
4. 进第 2 轮前读知识库 `references/nlp-knowledge-base.md`（NLP 技能）；
   如此到第 4 轮，最后一次把回答与「请复盘」一起发出，复盘前读评分量表；
5. 会话记录写入 `--output`（默认 `examples/session.json`）。

## 文件

```
week11作业/
├── .trae/skills/
│   ├── resume-interviewer/            # 通用技术岗面试技能
│   │   ├── SKILL.md
│   │   └── references/{interviewer-styles,evaluation-rubric}.md
│   └── nlp-interview-simulator/       # NLP / 算法岗面试技能（本作业新增）
│       ├── SKILL.md
│       └── references/{interviewer-styles,nlp-knowledge-base,
│                        evaluation-rubric,coding-challenges}.md
├── interview.py          # 编排入口：逐轮驱动 + 落会话记录（--skill / --jd）
├── harness/react.py      # ReAct 循环（改自参考工程）
├── harness/context.py    # 上下文组装：预算 + none/truncate
├── common/llm_client.py  # OpenAI 兼容客户端（改自参考工程）
├── common/trajectory.py  # 轨迹结构
├── skills/registry.py    # 技能发现、索引、加载正文、按需读引用文件
├── tools/registry.py     # 工具 schema + 执行（read_resume / load_skill / read_skill_file）
├── tools/resume_reader.py# PDF 按页取文字层
├── examples/
│   ├── sample.pdf        # 虚构简历（通用岗，可重建）
│   ├── sample_nlp.pdf    # 虚构简历（NLP 岗，可重建）
│   ├── answers.json      # 通用岗演示用预置回答
│   ├── answers_nlp.json  # NLP 岗演示用预置回答
│   └── nlp-jd.md         # 虚构 NLP 算法工程师 JD
├── test_pipeline.py      # 不花钱的自测：假模型驱动整条管线
└── requirements.txt
```

## 自测

```powershell
python -m unittest -v test_pipeline
```

10 项，全部用假模型驱动，不消耗真实调用：技能索引是否拼进 system、工具清单是否为
`read_resume / load_skill / read_skill_file`、能否加载技能正文、能否按需读引用文件
（含跨技能读）、引用文件路径越界是否被拦、循环能否执行工具并把结果回填成 `tool` 消息、
扫描件（无文字层）是否如实说明、`truncate` 压缩是否保住用户原话。

## 数据与边界

- `examples/sample.pdf`、`examples/sample_nlp.pdf` 是可直接打开的虚构简历；`answers*.json` 只供演示；
  `python examples/make_sample.py` 可重建两份简历。
- 只支持带文字层、未加密的 PDF；扫描件会提示需要 OCR，不会猜经历。
- 默认把逐轮问答写入 `--output` 指定的文件，请选私有路径；不写入真实简历以外的个人信息。
- 这是**模拟面试练习**，不冒充任何公司的官方招聘流程，也不做录用或淘汰判断。
