# 天津市房屋维修资金联网 RAG Agent（Week 10）

基于 **Python + DeepSeek API（对话 + Tool Calling + 联网 Search/Fetch）+ 纯本地文件分块 RAG** 实现的政策问答 Agent。

## 目录结构

```text
week10/
├── .env.example             # 环境变量模板（复制为 .env 并填入 DEEPSEEK_API_KEY）
├── requirements.txt         # Python 依赖
├── config.py                # 全局路径与 API 配置
├── data/
│   ├── raw/                 # 抓取或整理的原始政策文件（.json / .md / .txt）
│   ├── chunks/              # 本地分块结果 chunks.json
│   ├── index/               # 本地向量缓存 chunk_embeddings.npz
│   └── logs/                # 问答与工具调用轨迹 qa_history.jsonl
├── pipeline/
│   ├── crawler.py           # 政策网页抓取与本地种子加载
│   └── chunker.py           # 跨行断字修复 + 扫描件路由 + 层级语义分块
├── rag/
│   ├── retriever.py         # 状态过滤 + 双路召回 + RRF 融合
│   └── reranker.py          # Cross-Encoder / DeepSeek API 精排
├── agent/
│   ├── tools.py             # local_policy_rag + deepseek_web_search(信源分级) + deepseek_fetch_url
│   └── runner.py            # 防幻觉 System Prompt 与 Tool-Calling 主循环
├── tests/
│   └── eval_golden.py       # 4 类场景 8 题黄金测试集（支持 --offline 本地验收）
└── app_cli.py               # 命令行交互与单问入口
```

## 快速开始

```bash
conda activate py312
cd /Users/huifeidexitieshi/Documents/Agent_study/home-work/hub-CDtc/张佳宁/week10

# 1. 生成本地种子政策并完成预处理与层级分块
python pipeline/crawler.py
python pipeline/chunker.py

# 2. 无需 API Key，先验证本地双路召回 + RRF 融合 + 状态过滤
python tests/eval_golden.py --offline

# 3. 配置 DeepSeek API Key（或复制 .env.example 为 .env）
export DEEPSEEK_API_KEY="你的API_KEY"

# 4. 启动交互式 Agent（或直接传单条问题）
python app_cli.py
python app_cli.py "常规使用维修资金需要多少业主表决同意？"

# 5. 运行完整 8 题黄金测试集
python tests/eval_golden.py
```
