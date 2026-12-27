---
name: risk_data_lineage
description: 识别信用风险与市场风险数据的来源、流向和依赖，输出带工具证据的血缘清单
when_to_use: 用户问某个变量、指标、class、监管成分从哪来、流向哪、依赖谁，或要核对两段描述是否构成血缘时
triggers: 血缘,从哪来,流向,依赖,数据流,lineage,dataflow,来源,谁依赖,EAD,PD,LGD,VaR,spot
version: 1
---

# 信用风险 / 市场风险数据血缘识别

## 先分清对象

一次只追一条血缘，先判定对象属于哪一层：

1. **市场风险源码**：`damianhoward/risk-engine` 里的 Kotlin class，例如 `BlackScholesPricer`、`MarketData`、`ParametricVarCalculator`、`HistoricalSimulationVarCalculator`、`PnlExplainer`。
2. **信用风险词表**：EAD、PD、LGD、M 只出现在第 8 周语义目录的 `business-glossary`。源码里没有这些 class。
3. **监管口径**：Basel CRE / MAR、OSFI CAR。用来回答「这个成分按哪一章计算、由哪几块组成」，不代替源码赋值。

用户没给 class 名、也没给两段待判定文本时，先问清楚。不要空参调用，不要扫描全库。

## 步骤

1. **定范围**：写下本次对象（class / method / variable / 两段文本 / 监管节点），以及它属于源码、词表还是监管口径。答案开头写明本次范围。
2. **代码变量怎么流动**：属于源码时，调 `joern_dataflow`，必须带 `class_name`，一次一个 class。可用 `method_name`、`variable` 缩小范围。返回若标明 `local-def-use`，回答里照写这个引擎名。
3. **结构与事件**：需要字段清单或血缘事件时，调 `extract_code_entities`。源码一次一个 class；现成英文句子用 `text`。结构清单和模型事件分成两节写。模型暂无事件就写「模型暂无事件」。
4. **语义候选**：用户用自然语言描述，或要把词表和源码对照时，调 `semantic_embed`。过阈值只表示候选。词表命中只说明目录里有这个业务词。
5. **判定依赖**：已有候选，或用户给出 left / right 时，调 `verify_dependency`。原样引用工具返回的 `P(正类)`。正类同时覆盖「同一对象」和「有依赖」，回答里不要拆成工具没给的结论。源码里有没有赋值，以 `joern_dataflow` 为准。
6. **监管口径**：问 PD / LGD / EAD 按哪一章计算、FRTB SA 由哪几块组成、哪一版今天生效时，用 `query_graph`（`chain` / `components` / `timeline` / `exists`）。问某一句定义、某个系数、某个分位数时，用 `search_regulation`。图里没有的边就写「图里没有这条边」。
7. **失败处理**：`empty`、`timeout`、`exec_error` 分开说。同一组参数失败两次就停。缺的边不要补。
8. **出清单**：每条边写清 from → to、证据工具、引擎名或分数。信用风险词表命中写成「词表条目」，市场风险字段写成「源码字段」。

## 输出格式

```
范围：<源码 class / 词表 / 监管节点>
对象：<class.method.variable 或两段文本或监管节点>

| from | to | 关系 | 证据 | 出处 |
|---|---|---|---|---|
| ... | ... | 赋值 / 候选 / 正类 / CALCULATES | joern_dataflow 等 | local-def-use 或 P(正类) 或章节号 |

未证实：<查过但工具没有给出的边>
边界：<词表不是源码 / 分数不是监管报送结论>
```

## 自检

- [ ] 每条边都能在某次工具返回里找到对应名字或分数
- [ ] 出现 `local-def-use` 时，答案使用了这个引擎名
- [ ] 结构清单和模型事件是分开的两节
- [ ] EAD / PD / LGD 没有被写成 risk-engine 里的 class
- [ ] `empty` / `timeout` / `exec_error` 没有被混成一句「查不到」后补边
- [ ] 没有预测盈亏，没有改风险数字，没有把 CrossEncoder 分数写成 FRTB 报送结论

## 常见坑

- `semantic_embed` 过阈值只是候选，确认依赖要再调 `verify_dependency`；源码赋值仍以 `joern_dataflow` 为准
- `verify_dependency` 的正类不区分「业务上是同一个对象」和「存在依赖」
- 本机没有 Joern 时，数据流是过程内切片，名字是 `local-def-use`
- CRE50 是交易对手信用风险定义；表外项目的信用转换系数在 CRE20
- 参数法 VaR 与历史模拟 VaR 都叫 `valueAtRisk`，计算公式不是同一条，要分别查两个 class
- 检索永远返回最相似的几段，不能据此说「没有这条监管关系」
