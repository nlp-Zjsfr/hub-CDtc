---
name: pptx-rag
description: Use when the user wants to read, index, search, or answer questions from a local PowerPoint/.pptx file, including a new or different .pptx. Builds a per-deck local knowledge base from text, tables, speaker notes, and optional image captions, then retrieves relevant pages with BM25 + Qwen3-Embedding BiEncoder (each top10, fused by RRF). Use for requests like 读取这个PPT, 基于这份课件回答问题, 把PPT做成知识库, RAG检索pptx.
whenToUse: 用户提到读取/分析/检索/基于某个 .pptx 或课件回答问题；或给出新的 .pptx 文件。
---

# PPTX RAG（通用课件检索）

把任意本地 `.pptx` 做成独立、可复用的本地 RAG 工作区，再按页检索。不要把这套流程绑死到某一门课件、某一章节或固定文件名。

## 安全与边界

- **不修改源文件**；只读取用户给的 `.pptx`。
- **每个课件一个工作区**，不要把不同课件的索引混合；换课件时使用新的 `--out` 或默认自动生成的新工作区。
- **不要启动网页服务器/常驻进程**。这里只运行短生命周期命令，避免留下后台任务。
- 回答只能基于检索到的课件内容；每个事实后标注 `（第X页）`。超出课件范围时明确说“课件中没有提到”，不要用常识补全。
- 正常检索完全在本地完成；只有生成“画面说明”时会调用 DeepSeek，且可用 `--no-vision` 关闭。

## 环境

优先使用本机已装依赖的解释器：

```powershell
$py = "D:\Users\52963\anaconda3\python.exe"
```

若该路径不存在，再使用 `python`。依赖在 skill 的 `requirements.txt` 中（`python-pptx`、`numpy`、`torch`、`transformers`、`openai`、`pywin32`）。缺少依赖时安装后再继续。

本地 embedding 模型固定为：

```text
D:\deeplearning\week10\homework\qianwen    # Qwen3-Embedding-0.6B
```

可用 `--embedding-model` 或 `EMBEDDING_MODEL_PATH` 覆盖，但必须和建库/查询保持一致。

## 第 1 步：建库

先确认用户给的 `.pptx` 路径。命令模板（`$skill` = 本 skill 的 base directory）：

```powershell
& $py "$skill\scripts\pptx_rag.py" build --pptx "D:\path\deck.pptx"
```

默认行为：

- 提取每页文字、表格、讲者备注；
- 用 PowerPoint 导出逐页 PNG；
- 调用 DeepSeek 多模态模型生成画面说明；
- 用 Qwen3-Embedding 生成文档向量；
- 建 BM25 + BiEncoder 索引并做一次强制自检检索；
- 结果写到 `<当前目录>\.pptx-rag\<文件名>-<路径hash>\`，除非传 `--out`。

常用选项：

- `--no-vision`：**零 DeepSeek API 调用**，只索引文字/表格/备注（缺失图片语义）；
- 当用户明确要避免 token 消耗、只要文字检索，或没有 `DEEPSEEK_API_KEY` 时，用 `--no-vision`；
- 当用户的问题涉及图片、图表、示意图或版面关系时，不要用 `--no-vision`，并先告知用户建库会调用一次多模态模型；
- `--out "..."`：指定工作区；
- `--force`：源文件未变也强制重建；
- `--force-render`：强制 PowerPoint 重导页面图片。

建库可能耗时；不要频繁重复建库。源文件 hash、vision 模式和 embedding 模型一致时，脚本会自动复用已有工作区。

### 建库成功的判据

读取命令最后输出的 JSON，确认：

```text
ok = true
self_check.ok = true
slides > 0
self_check.biencoder.available = true
retrieval = "bm25+biencoder"
```

如果 `self_check.ok` 为 false，不要继续猜答案；先查 `self_check.error` 或运行 `info`。

## 第 2 步：检索

使用同一个 `workspace`（建库 JSON 里已给出）：

```powershell
& $py "$skill\scripts\pptx_rag.py" search `
  --workspace "<build 输出的 workspace>" `
  --query "用户问题" --top-k 10
```

返回格式要点：

- `routes.bm25`：BM25 自己的 top10；
- `routes.biencoder`：BiEncoder 自己的 top10；
- `fusion`：RRF（k=60）融合信息；
- `results`：融合后的 top10（每项有 `content`、`slide`、`rrf_score`、`bm25_rank`、`biencoder_rank`）；
- `biencoder.available` 应为 true。

如果结果不够：

```powershell
# 直接读某一页全文
& $py "$skill\scripts\pptx_rag.py" slide --workspace "<workspace>" --slide 21

# 看全部页码与标题
& $py "$skill\scripts\pptx_rag.py" outline --workspace "<workspace>"
```

先换问题表述、用课件术语，或看目录后再按页读取；不要一次无脑翻全书。

## 第 3 步：回答

- 用中文（或用户使用的语言）回答，先结论后依据。
- 每个事实/数字/步骤后用 `（第X页）` 标注来源。
- 多页依据可写 `（第X、Y页）`。
- 以 `results[].content` 和必要时 `slide` 的全文为准；不要编造页码。
- 检索结果没有覆盖的问题，明确说“课件中没有提到”。
- 不要调用 DeepSeek API 去二次生成答案；你（当前 Agent）负责基于检索结果回答。

## 诊断

```powershell
& $py "$skill\scripts\pptx_rag.py" info --workspace "<workspace>"
```

常见失败：

- `BiEncoder 未就绪`：检查 `D:\deeplearning\week10\homework\qianwen` 是否存在，确认 `torch`/`transformers` 可用；重建工作区。
- 缺少 `embeddings.npy` / `embedding_meta.json`：重新 `build`（加 `--force`）。
- `corpus_sha256` 不一致：索引与向量不是同一版，重新 `build --force`。
- 没有 PowerPoint：会退化为文字/表格/备注索引；要图片内容需要修复 PowerPoint 后 `build --force-render`。
- 没有 `DEEPSEEK_API_KEY`：若不需要图片语义，用 `--no-vision`；否则先配置 key。
- `.ppt` 老格式：先让用户用 PowerPoint “另存为 .pptx”，本 skill 只接受 `.pptx`。

## 不要做

- 不要硬编码某门课件的标题、页码或“记忆与技能”等特定内容；
- 不要启动旧项目的 web app 并把问题路由到固定索引；
- 不要把不同 `.pptx` 写进同一个固定 `data/` 目录。

