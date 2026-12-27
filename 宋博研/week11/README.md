# 作业：每天收集 24 小时 AI 圈新闻（`ai_news_24h` 技能）

一个**自包含**的技能包：`SKILL.md` 是技能定义（与 week11 的 `skills/<name>/SKILL.md` 同一套 frontmatter 格式），
`ai_news_24h/` 是随技能附带的采集脚本，`sources.json` 是新闻源清单，`tests/` 是离线测试。

> 整个 `homework/` 目录只依赖 `requests` 和 Python 标准库，不引用、不改动、不依赖任何外部目录；
> 默认的输入（`sources.json`）、输出（`outputs/`）都落在本目录内，按脚本文件所在位置解析，与当前工作目录无关。

## 目录结构

```
homework/
├── SKILL.md                  # 技能定义：何时用 / 步骤 / 输出格式 / 自检 / 常见坑
├── README.md                 # 本文件
├── requirements.txt          # 只依赖 requests
├── sources.json              # 新闻源清单（9 个源，可按权重、限流单独配置）
├── ai_news_24h/
│   ├── __init__.py
│   ├── __main__.py           # 入口：python -m ai_news_24h
│   ├── cli.py                # 命令行参数与输出
│   ├── config.py             # 路径、sources.json 校验、时区
│   ├── feeds.py              # RSS/Atom/RDF 抓取与解析、时间解析、HTML 清洗
│   ├── curate.py             # 24h 时间窗、URL/标题去重、关键词分类、排序、每源限流
│   ├── render.py             # Markdown 日报渲染
│   └── pipeline.py           # 抓取 → 解析 → 过滤 → 去重 → 分类 → 渲染 → 落盘
├── tests/
│   ├── fixtures/             # 离线 RSS / Atom 样例
│   └── test_ai_news_24h.py   # 36 条离线单元测试（不联网、不调模型）
└── outputs/                  # 每日日报 ai_news_<YYYY-MM-DD>.md
```

## 运行

```bash
cd week11/homework
pip install -r requirements.txt

# 生成当天（最近 24 小时）日报，写到 outputs/ai_news_<日期>.md
python -m ai_news_24h

# 指定窗口终点（ISO 时间或 YYYY-MM-DD；不带时区按 --tz 解释，只给日期取当天 23:59:59）
python -m ai_news_24h --now 2026-12-21
python -m ai_news_24h --now 2026-12-21T21:00:00+08:00

# 常用开关
python -m ai_news_24h --window-hours 48          # 放宽到 48 小时
python -m ai_news_24h --limit-per-source 15      # 每源最多保留条数
python -m ai_news_24h --tz Asia/Shanghai         # 日报时区
python -m ai_news_24h --print                    # 把 Markdown 直接打到终端（不写文件用 --no-save）
python -m ai_news_24h --json                     # 输出结构化 JSON（含日报正文），方便下游处理
python -m ai_news_24h --sources my_sources.json --output-dir some_dir
```

也可以用绝对路径直接跑脚本（cron / launchd 场景）：

```bash
python /path/to/week11/homework/ai_news_24h/__main__.py
```

每天定时跑的例子（每天 08:05，输出仍落回本目录 `outputs/`）：

```cron
5 8 * * * cd /path/to/week11/homework && python -m ai_news_24h >> outputs/cron.log 2>&1
```

不需要任何 API Key、不需要模型：抓取、过滤、去重、分类、渲染全部是确定性逻辑。

## 工作流程

1. **时间窗**：以运行时刻 `now` 为终点，`[now - window_hours, now]`，所有时间先转 UTC 再比较；展示时换算到日报时区（默认 `Asia/Shanghai`）。
2. **并发抓取**：`sources.json` 里的 9 个 RSS/Atom 源（OpenAI、Google DeepMind、量子位、TechCrunch AI、The Verge AI、MIT Tech Review AI、Ars Technica AI、WIRED AI、MarkTechPost），最多 6 线程并发；单个源超时/HTTP 错误/解析失败只记入「未覆盖的源」，不影响其他源。
3. **解析**：支持 RSS 2.0、Atom、RDF；Atom 优先 `published`，缺失时退回 `updated`；`description`/`summary`/`content` 去 HTML 标签、反转义、截断到 180 字。
4. **过滤**：无发布时间、早于窗口、晚于生成时间、缺标题或链接的条目全部剔除并计数，写入日报「采集自检」。
5. **每源限流**：每源默认最多 20 条（`sources.json` 里可用 `limit` 针对单个源覆盖，MarkTechPost 设为 10），按时间新的优先保留。
6. **去重**：链接归一化（去 `utm_*` / `fbclid` / `gclid` 等跟踪参数、去 fragment、去末尾斜杠、host 小写）相同，或标题归一化（小写、去标点空白）相同则合并；主条目取来源权重高的（同权重取发布时间早的），其余来源记入「另见」。
7. **分类与排序**：关键词命中 模型与产品 / 融资与商业 / 政策、监管与安全 / 研究与论文 / 行业动态 五类，英文按单词边界匹配（`capital` 不会误中 `api`）；同类内来源权重降序、发布时间降序。
8. **渲染**：Markdown 日报含时间窗、重点速览（按权重取前 5）、分类清单（标题/链接/来源/时间/摘要/另见）、未覆盖的源、采集自检。

## 测试

```bash
cd week11/homework
python -m unittest discover -s tests -v
```

36 条离线单元测试，不联网：

- RSS / Atom / RDF 解析、HTML 清洗、6 种时间格式解析
- 时间窗边界（包含起止、1 秒外剔除、无日期剔除）
- URL 归一化、标题归一化、跨源去重、同权取早、每源限流
- 中英文分类关键词、英文单词边界、research 源强制归类、排序
- 假 fetcher 端到端管线：计数、去重、失败源、空窗口、写文件
- `--now` 解析、配置校验
- 自包含约束：包内仅 import 标准库 + `requests`、不出现外部目录名
- `SKILL.md` frontmatter / 四个必备章节 / 命令引用

## 设计说明

- **为什么是「技能 + 脚本」**：`SKILL.md` 延续 week11 的渐进式披露格式（`name / description / when_to_use / triggers / version` + 步骤 / 输出格式 / 自检 / 常见坑），模型命中后照步骤执行；脚本把确定性的抓取、时间窗、去重、分类做好，减少模型逐条判断的出错面。
- **为什么严格剔除无日期条目**：宁可少一条，也不能把旧闻当新闻；所有剔除数量都在「采集自检」里报账。
- **为什么只用规则去重**：跨源标题措辞不同的语义合并有误合并风险，留给「补写今日要点」这一步人工/模型判断；规则层只合并铁定重复的同链接/同标题。
- **为什么不接 arXiv 默认源**：cs.AI 一次更新数百篇，没有质量信号，会淹没新闻；需要时可把 `kind: "research"` 的源加入 `sources.json` 并用 `limit` 限流，分类会自动归到「研究与论文」。
- **扩展新闻源**：在 `sources.json` 的 `sources` 里加一项（`id` 唯一、`url` 为 http/https、`weight` 为整数、可选 `kind` / `limit`）即可，不改代码。

## 实测结果

运行环境：conda 环境 `dl`，Python 3.12.11，`requests 2.34.2`。

**离线测试**：31/31 通过（`python -m unittest discover -s tests -v`，约 0.07 秒，不联网）。

**真实联网运行**（2026-12-21 20:22，Asia/Shanghai）：

```bash
python -m ai_news_24h
# 已生成：.../week11/homework/outputs/ai_news_2026-12-21.md
# 时间窗：2026-12-20 20:22 — 2026-12-21 20:22（Asia/Shanghai）
# 采集：9/9 个源成功，窗口内 18 条，去重后 18 条
```

- 耗时：约 2.3 秒（9 个源并发抓取 + 解析 + 渲染）。
- 9 个源全部成功：OpenAI News、Google DeepMind Blog、量子位、TechCrunch AI、The Verge AI、
  MIT Technology Review AI、Ars Technica AI、WIRED AI、MarkTechPost。
- 窗口内 18 条，去重 0 条；剔除了 1,653 条早于时间窗的历史条目（feed 本身带全量历史），
  无发布时间 / 未来时间 / 缺标题或链接均为 0 条。
- 分类分布：模型与产品 6 · 政策、监管与安全 3 · 研究与论文 1 · 行业动态 8 · 融资与商业 0（空分类不输出）。
- 生成文件：`outputs/ai_news_2026-12-21.md`。
