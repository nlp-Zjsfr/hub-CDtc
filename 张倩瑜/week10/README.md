# 信用风险 / 市场风险 · 检索与关系图

同一批监管网页，两套索引。检索回答「这一段怎么写」，图回答「它们是什么关系」。

对话走 DeepSeek。检索的向量索引用本地 Qwen3-Embedding-0.6B，图查询不调用模型。

## 语料

短链接 `basel_framework/chapter/CRE/20.htm` 会跳到框架壳页面，正文不在 HTML 里。这里用的是 BIS 带生效日的版本页，以及 OSFI CAR 2026 第 4、第 5 章。

| 来源 | 内容 |
|---|---|
| CRE20 | 信用风险标准法。表外项目的信用转换系数在 20.94 |
| CRE32 | IRB 风险成分 PD、LGD、EAD、M。2023-01-01 版今天生效，2028-11-01 版尚未生效 |
| CRE50 | 交易对手信用风险的定义。不是表外章节 |
| MAR11、MAR20–23、MAR30、MAR33 | 市场风险标准法、敏感度法、内部模型法、Expected Shortfall |
| d457 | 2019 年市场风险标准的出版说明，取代 2016 年文本，2022-01-01 生效 |
| OSFI CAR 2026 第 4、第 5 章 | 加拿大标准法与 IRB |

CRE50 的页面标题是 Counterparty credit risk definitions。表外敞口换算在 CRE20。

## 模型

对话：

```powershell
$env:LLM_API_KEY = "<deepseek key>"
# 省略下面两行时，默认就是 DeepSeek
$env:LLM_BASE_URL = "https://api.deepseek.com"
$env:LLM_MODEL = "deepseek-v4-flash"
```

向量：`models/Qwen3-Embedding-0.6B`。目录里没有权重时，`python knowledge/build.py` 会从 Hugging Face 拉取。建好的索引是 `data/reg/faiss.bin`，1024 维，IndexFlatIP。

## 运行

```powershell
cd C:\Users\Qiany\hub-CDtc\张倩瑜\week10
pip install -r requirements.txt
python knowledge/build.py
python main.py --probe
python eval/rag_eval.py
python eval/graph_eval.py
uvicorn service.app:app --host 127.0.0.1 --port 8022
```

浏览器打开 http://127.0.0.1:8022 。重新下载原文：`python knowledge/build.py --fetch`。

```powershell
python main.py "OSFI 第5章要用的 PD，Basel 哪一章在计算？"
```

## 两个工具

| 工具 | 回答 | 不要用它做 |
|---|---|---|
| `search_regulation` | 一个数字、一个定义、某一段原文 | 多跳、一共有几个、哪版生效、有没有某条关系 |
| `query_graph` | `chain` / `components` / `timeline` / `exists` | 抄一个风险权重或一段长原文 |

向量路是 Qwen3-Embedding-0.6B 加 FAISS IndexFlatIP，关键词路是 BM25，hybrid 按排名做 RRF。DeepSeek 只负责对话。

## 这次评测

检索 9 题，Hit@5：vector 8/9，BM25 7/9，hybrid 8/9。没进前 5 的是敏感度定义（MAR21.1）：向量路第 15，BM25 第 7。图题 12/12，敏感度的 delta、vega、curvature 由图的 `components` 回答。三道否证题里，检索仍然各返回了一段相似原文，不能把「没排进来」说成「没有这条关系」。
