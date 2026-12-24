# Week 11：个人复习知识 RAG + Skill-Aware Harness

在 **Week 10** 的本地 RAG 架构基础上整理升级，新增 **任意本地路径文档清洗/提纲提取** 与 **标准 Skill 动态发现加载机制（Harness）**。

## 从 Week 10 到 Week 11 的架构演进

| 模块 | Week 10 原架构 | Week 11 整理升级后 |
|---|---|---|
| 数据接入 | `pipeline/crawler.py`（固定抓天津政策）+ `chunker.py` | `pipeline/ingestor.py`：**支持任意本地路径**（`.md/.txt/.json/.pdf/.docx`）一键清洗、层级分块并**自动提炼知识大纲**（`data/outline.md`） |
| 检索与精排 | `rag/retriever.py` + `rag/reranker.py` | 完整保留并精简：**本地 BGE 向量（MPS 加速）+ 关键词双路 RRF 融合 + 本地 BGE Cross-Encoder 精排**，新增热刷新 `reload()` |
| 技能层 | 无 | 新增 `skills/<skill名>/SKILL.md`：放入你的任意自定义 Skill，Harness 启动时自动发现（渐进式披露） |
| 运行宿主 | `agent/runner.py`（联网 RAG 循环） | `harness/skill_loader.py` + `harness/tools.py` + `harness/runner.py`：**大纲引导 → 按需 `load_skill` → RAG 检索原文 → 按 Skill 规范生成**，支持 `--no-skills` 对照 |

## 快速使用

```bash
conda activate py312
cd /Users/huifeidexitieshi/Documents/Agent_study/home-work/hub-CDtc/张佳宁/week11

# 1. 把你的自定义 Skill 放进 skills/<你的技能名>/SKILL.md，检查是否被自动发现
python main.py --list-skills

# 2. 指定你的本地复习笔记路径，完成清洗、分块、大纲提炼并提问
export DEEPSEEK_API_KEY="你的API_KEY"
python main.py --path "/你的/本地笔记/文件夹路径" "帮我按大纲生成一份 RAG 复习简报"

# 3. 也可以直接进入交互模式，随时用 `/path 路径` 切换复习资料
python main.py
```
