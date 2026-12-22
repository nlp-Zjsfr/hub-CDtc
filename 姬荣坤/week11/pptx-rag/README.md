# pptx-rag

一个通用的 DSH skill：把任意本地 `.pptx` 变成**按课件隔离**的本地 RAG 知识库，然后按页检索。

## 核心流程

1. 提取每页文字、表格、讲者备注；
2. PowerPoint 导出逐页 PNG；
3. 可选：用 DeepSeek 多模态模型补充图片/图表的画面说明（`--no-vision` 可关闭）；
4. 本地 Qwen3-Embedding-0.6B 编码每页内容；
5. 查询时 BM25 与 BiEncoder 各召回 top10，RRF 融合为最终 top10；
6. 返回精确页码、两路排名、分数和完整页面内容。

## 使用

```powershell
$py = "D:\Users\52963\anaconda3\python.exe"
$skill = "C:\Users\52963\.dsh\skills\pptx-rag"

# 建库；默认会调用 DeepSeek 生成画面说明
& $py "$skill\scripts\pptx_rag.py" build --pptx "D:\path\new_deck.pptx"

# 零 API token 建库：只读文字、表格、备注
& $py "$skill\scripts\pptx_rag.py" build --pptx "D:\path\new_deck.pptx" --no-vision

# 查询
& $py "$skill\scripts\pptx_rag.py" search --workspace "<build 输出的 workspace>" `
  --query "你想问的问题" --top-k 10

# 读某一页 / 看目录 / 看索引状态
& $py "$skill\scripts\pptx_rag.py" slide --workspace "<workspace>" --slide 3
& $py "$skill\scripts\pptx_rag.py" outline --workspace "<workspace>"
& $py "$skill\scripts\pptx_rag.py" info --workspace "<workspace>"
```

不传 `--out` 时，工作区默认在：

```text
<当前目录>\.pptx-rag\<PPT文件名>-<PPT绝对路径hash>\
```

每个课件独立工作区，不覆盖其它课件。需要指定目录就传 `--out "..."`。

## 依赖

```powershell
pip install -r requirements.txt
```

需要本地 embedding 模型：

```text
D:\deeplearning\week10\homework\qianwen
```

重新建库/换模型时可以用 `--embedding-model` 或环境变量 `EMBEDDING_MODEL_PATH` 指定别的路径。

## 不做什么

- 不启动网页服务器或常驻进程；
- 不修改源 `.pptx`；
- 不把不同课件混进同一个索引；
- 没有 `--no-vision` 时，画面说明会调用 DeepSeek API（一次建库一次调用，结果缓存）；
- 没有 PowerPoint 时退化为文字/表格/备注索引，不伪造图片内容。

## 验证顺序

建库结束的 JSON 中检查：

- `ok: true`
- `self_check.ok: true`
- `slides` / `captions` / `images`
- `retrieval: "bm25+biencoder"`
- `self_check.biencoder.available: true`

然后用一个能直接从课件标题定位的问题跑 `search`，确认返回 `routes.bm25` 和 `routes.biencoder` 各 10 项、`fusion.method` 是 `rrf`。
