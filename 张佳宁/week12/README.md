# Week 12：个人复习 RAG + Skill 渐进加载 + Subagent 多智能体协作

在 **Week 11** 完整功能（任意本地路径 `.pptx/.md/.txt/.json/.pdf/.docx` 清洗入库、知识大纲提炼、本地 BGE 双路 RRF 召回 + Cross-Encoder 精排、Skill 渐进式披露、可视化工作台）的基础上，新增 **Subagent 委派与上下文隔离架构**。

- **完整项目阅读文档（必看）**：[PROJECT_READING_GUIDE.md](./PROJECT_READING_GUIDE.md)

## 新增 Subagent 列表

| Subagent | 角色 | 适用时机 | 白名单工具 |
|---|---|---|---|
| `research_subagent` | 知识库深挖研究员 | 跨多周对比、多角度深挖检索、收集全面证据包 | `get_knowledge_outline`, `search_review_notes` |
| `quiz_subagent` | 自测出题与解析专家 | 设计带参考答案与课件出处的自测题 | `get_knowledge_outline`, `search_review_notes` |
| `reviewer_subagent` | 事实核验与查漏审校员 | 核验草稿事实依据、检查引用与遗漏考点 | `get_knowledge_outline`, `search_review_notes` |

## 快速启动

```bash
conda activate py312
cd /Users/huifeidexitieshi/Documents/Agent_study/home-work/hub-CDtc/张佳宁/week12

python main.py --list-skills
python main.py --list-subagents

export DEEPSEEK_API_KEY="你的API_KEY"
python service/app.py
# 本机打开 http://127.0.0.1:8024
```
