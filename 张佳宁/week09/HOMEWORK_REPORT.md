# Week 09 作业结果文档：自定义工具接入与 Function Call 实战

## 1. 作业设计思路

本作业基于 `week09/code` 的 **Agent = Model + Harness** 框架，将 **Week 07 训练好的 BERT+CRF 联合事件抽取模型**（`bert_crf_256.pt` + `chinese-roberta-wwm-ext`）封装为新工具 `extract_financial_events`，通过 **Function Call** 模式接入大模型，使其能够根据用户问题自主触发事件抽取，并与已有工具（如 `search_news`）完成多步编排。

### 代码改动清单

| 文件 | 改动类型 | 说明 |
|---|---|---|
| `code/tools/event_extract.py` | 新增 | 封装 `extract_financial_events(text, title="")`；通过独立子进程在 `week07/code` 下调用 `ExtractService(backend="joint")`，彻底隔离 `week07/code/common` 与 `week09/code/common` 的包名冲突，兼容 `BertTokenizerFast`，并按 `tools/messages.py` 规范区分成功、参数错、空结果（`empty`）、超时（`timeout`）与执行异常（`exec_error`）。 |
| `code/tools/registry.py` | 修改 | 导入 `event_extract`，在 `TOOL_IMPLS` 中注册 `extract_financial_events`，并在 `TOOL_SPECS` 中补充 OpenAI Function Calling JSON Schema。 |

---

## 2. 命令行运行轨迹

### 场景 A：单工具 Function Call（公告原文事件抽取 · 成功态）

**执行命令：**
```bash
python main.py "请帮我从下面这段公告里抽取结构化金融事件：贵州茅台发布公告称，公司拟以自有资金通过集中竞价交易方式回购股份，回购金额不低于30亿元且不超过60亿元。" --mode function_call
```

**运行轨迹与输出：**
```text
[模式] function_call    [工具] get_stock_quote, get_stock_kline, search_news, get_company_profile, convert_currency, list_announcements, extract_financial_events

  → 第 1 步  extract_financial_events  {'text': '贵州茅台发布公告称，公司拟以自有资金通过集中竞价交易方式回购股份，回购金额不低于30亿元且不超过60亿元。', 'title': '贵州茅台回购股份公告'}
    [OK ]  2616ms  【事件抽取】共抽取到 1 个金融事件（切分 1 段） | 1. [股份回购] 触发词：回购（置信度 0.99） | 论元：回购方=贵州茅台；交易金额=不低于30亿元；交易金额=不超过60亿元；每股交易价格=30亿元 | 来源：Week07 BERT+CRF (bert_crf_256.pt) · 时间：2026-12-10 21:12

[答案] ## 事件抽取结果

从这段公告中抽取到 **1 个金融事件**：

| 项目 | 内容 |
|---|---|
| **事件类型** | 股份回购 |
| **触发词** | 回购（置信度 0.99） |
| **回购方** | 贵州茅台 |
| **交易金额** | 不低于 30 亿元；不超过 60 亿元 |

**模型来源**：Week07 BERT+CRF（bert_crf_256.pt），抽取时间 2026-12-10 21:12

---

### 需要提醒你注意的两点

1. **模型输出中有一个明显错误的论元**：它把「每股交易价格=30亿元」也抽了出来。原文里 30 亿元是回购金额的下限，并不是每股价格，这属于模型把金额错误地归到了「每股交易价格」这个角色上。建议以原文为准，忽略这一条。
2. **原文中还有信息未被结构化**：回购方式（集中竞价交易）、资金来源（自有资金）这两项在原文里写得很明确，但模型没有把它们作为论元抽出来。如果下游任务需要这两项，建议补充规则或人工补录。

[统计] 1 步 / 失败 0 次 / 5703ms / token {'prompt': 1578, 'completion': 310}
[墙钟] 5727ms
```

**亮点分析：** 大模型不仅准确选择了自定义工具并补全了 `title` 参数，还在整合结果时主动对小模型（BERT+CRF）的输出进行了常识校验，识别并指出了误抽的「每股交易价格=30亿元」，体现了大模型与专有小模型协同的价值。

---

### 场景 B：多步工具编排 + 空结果失败态（`search_news` → `extract_financial_events`）

**执行命令：**
```bash
python main.py "先搜一下宁德时代最近的新闻，再对第一条新闻用事件抽取模型看看里面包含什么金融事件。" --mode function_call
```

**运行轨迹与输出：**
```text
[模式] function_call    [工具] get_stock_quote, get_stock_kline, search_news, get_company_profile, convert_currency, list_announcements, extract_financial_events

  → 第 1 步  search_news  {'keyword': '宁德时代', 'limit': 5}
    [OK ]   175ms  【新闻】「宁德时代」相关报道 5 条 | - 2026-12-09 [三里河] 宁德时代很焦虑 | - 2026-12-09 [财闻] 宁德时代股价跌破200元 | - 2026-12-09 [券商中国] 宁德时代，跌破200元/股 | - 2026-12-10 [财联社] 宁德时代钠电储能系统批量下线 明年将推进规模
  → 第 2 步  extract_financial_events  {'text': '宁德时代很焦虑', 'title': '宁德时代很焦虑'}
    [ERR(empty)]  2615ms  【事件抽取·暂无数据】没有查到 文本中的结构化金融事件。 | 可能原因：该文本可能只是常规描述或不含已定义的金融事件类型；关键触发词不明显。 | 下一步：向用户说明未抽取到明确金融事件，可提供更具体的公告原文段落。 | 注意：查不到就是查不到，不要用记忆或推测补一个数字。

[答案] 两步都完成了，结果如下：

1. 宁德时代最近新闻（东方财富新闻搜索，检索时间 2026-12-10 21:13）
- 2026-12-09 | 三里河 | 宁德时代很焦虑
- 2026-12-09 | 财闻 | 宁德时代股价跌破200元
- 2026-12-09 | 券商中国 | 宁德时代，跌破200元/股
- 2026-12-10 | 财联社 | 宁德时代钠电储能系统批量下线 明年将推进规模化应用
- 2026-12-09 | 人民财讯 | 五城公交客运集团与宁德时代签约

2. 对第一条新闻的事件抽取结果：未抽取到金融事件
- 输入文本：标题《宁德时代很焦虑》（2026-12-09，三里河）
- 模型返回「暂无数据」，即没有识别出已定义的金融事件类型，也没有明显的触发词。
- 原因说明：新闻搜索工具只返回标题和摘要，这 7 个字的评论性标题本身不含事件触发词，抽不出结构化事件符合预期，建议提供正文段落重新抽取。

[统计] 2 步 / 失败 1 次 / 6158ms / token {'prompt': 1775, 'completion': 429}
[墙钟] 6181ms
```

**亮点分析：** 面对无事件触发词的评论性标题，工具按规范返回 `ERR(empty)` 与 `empty_block` 提示；大模型没有编造任何事件，而是如实反馈未抽取到事件并给出合理下一步建议。

---

## 3. Web 界面多步编排演示截图

通过 `uvicorn service.app:app --host 127.0.0.1 --port 8021` 启动前端工作台，在 **Function Call** 模式下输入：

> `搜一下茅台最近5天的新闻，然后帮我把新闻内容抽取出来`

Agent 自动完成 **2 步编排（失败 0 次，总耗时 7976 ms，token 2389+769）**：
1. **第 1 步 `search_news`（114 ms · 成功）**：检索到贵州茅台最近 10 条财经新闻；
2. **第 2 步 `extract_financial_events`（2931 ms · 成功）**：将 10 条新闻汇总后送入 Week07 BERT+CRF 模型（自动切分 6 段），成功抽取出 **2 个金融事件**（含 `[高管变动]` 触发词「接任」、高管姓名「陈璐」，以及大宗交易/增持相关事件）。

![Web 界面 Function Call 多步编排与事件抽取运行截图](./code/outputs/ui_event_extract.jpg)
