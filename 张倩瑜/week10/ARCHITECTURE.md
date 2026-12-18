# 信用风险 / 市场风险的知识层

监管文本会改版。模型训练截止之后的 CRE、CAR、FRTB 条文，要在回答前查到，并且能指回章节。单点事实和关系不是同一类问题，所以是两套索引。

## 检索

离线：下载 HTML，去掉脚注和导航，按段落切开。表格改成带竖线的行，超过 20 行就分段，每段重复表头。每一块带 `source_id`、段落号、生效日和 URL。

在线：中文问句先补英文术语（违约概率补上 probability of default，表外补上 credit conversion factor）。若调用方已经用 regulator 或 family 限定范围，这些词会从查询里拿掉，避免机构名把封面式的句子顶上来。过滤发生在打分之前。

向量路是 Qwen3-Embedding-0.6B，1024 维，文档侧不加指令，查询侧用模型自带的 query 指令。向量已 L2 归一化，FAISS `IndexFlatIP` 的内积就是余弦。1259 条大约 5MB，精确检索足够，没有再上近似索引。元数据过滤用 `IDSelectorBatch`，搜索时只在允许的 id 里打分。

关键词路是 BM25。两路都丢掉分数不大于 0 的块。RRF 看排名，k=60，每路先取 20 名再融合。9 题 Hit@5：vector 8/9，BM25 7/9，hybrid 8/9。敏感度问句 “delta vega and curvature sensitivities” 里，定义段 MAR21.1 在向量路排第 15、BM25 排第 7，hybrid 前 5 落到后面的敏感度段落。中文表外问句的 hybrid 第一名是 CRE20 20.94。

尚未生效的 CRE32（2028-11-01）默认不进检索。要看那一版时把 `include_scheduled` 打开。

## 图

先列出检索答不好的题，再定关系，只用规则抽。抽不到的边不会被补上。

| 关系 | 用来回答 |
|---|---|
| `ALIGNS_WITH` / `REQUIRES` / `CALCULATES` | OSFI 第 5 章到 CRE32：两边都连着 PD |
| `ALIGNS_WITH` / `PART_OF` / `CONVERTS` | OSFI 第 4 章到表外项目：标准法用 CCF |
| `COMPONENT_OF` | 市场风险标准法的三块；敏感度法的 delta、vega、curvature |
| `CALCULATES` | IRB 的 PD、LGD、EAD、M |
| `SUPERSEDES` / `REPLACES` | CRE32 两版；d457 取代 2016 年文本 |
| `USES` / `MEASURES_WITH` | 内部模型的违约风险仍用 VaR；可建模部分用 ES 的 97.5 分位 |
| `exists` 且没有边 | CRE20 不 `REQUIRES` PD；CRE50 不 `CONVERTS` 表外项目；ES 不 `REPLACES` VaR |

每条边带 URL、段落号、引文和抽法。版本边的依据是 BIS 版本 URL 上的生效日，抽法写成 `bis-version-url`，不伪装成正文句子。

图里说「没有这条边」，指的是这几类关系里没有抽出这一条。两个词在原文里是否同时出现，要再检索。

## 评测为什么分开

检索题只看前 5 段里有没有目标章节和目标短语。图题看路径上的节点、组件集合是否相等、版本状态、以及存在与否。否证题额外跑一次检索，记录它仍然返回了哪一段。

12 道图题全部由规则图回答。题量小，这个 12/12 只说明这张图覆盖了事先列好的题，不能外推成监管问答的总准确率。

## 对话

`harness/react.py` 把两个工具的 schema 交给 DeepSeek。密钥用 `LLM_API_KEY` 或 `DEEPSEEK_API_KEY`，默认地址 `https://api.deepseek.com`，默认模型 `deepseek-v4-flash`。没有密钥时，检索和图的接口照常工作，对话在第一步停下。
