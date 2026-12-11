# Data Lineage Finder

市场风险引擎的数据血缘 Agent。模型决定下一步，harness 负责执行、把观察送回去、把失败说清楚。

## 流水线

用户点名一个 class 或给出两段文本。循环在 `harness/react.py`，只有这一份。Function Call 把四个 schema 交给模型；CLI 只给 `run_cli`，子进程里跑白名单命令。

```
问题
  → joern_dataflow          一个 class 内的变量 def-use
  → extract_code_entities   第 7 周 BERT 事件 + Kotlin 结构清单
  → semantic_embed          第 8 周 BiEncoder 召回
  → verify_dependency       第 8 周 CrossEncoder 判定
  → 回答（只引用工具返回里出现过的名字和分数）
```

仓库是 [damianhoward/risk-engine](https://github.com/damianhoward/risk-engine)，Kotlin 权益期权引擎：定价、Greeks、VaR、PnL explain、报告。信用风险的 EAD / PD / LGD 只在第 8 周语义目录的 business-glossary 里，源码中没有这些 class。

## 四个工具

| 工具 | 实现 | 不做什么 |
|---|---|---|
| `joern_dataflow` | 有 Joern 时跑 `tools/joern_query.sc`。没有时返回标明 `local-def-use` 的过程内切片 | 不接受空的 class 名，不扫描全库 |
| `extract_code_entities` | `week07/outputs/l2_bert.pt`。源码先渲染成训练同款英文再抽取 | 不把解析器列出的字段叫成模型事件 |
| `semantic_embed` | `week08` cosine BiEncoder，4 层，mean pooling。只回前 8 维和 top-k | 过阈值只是候选 |
| `verify_dependency` | `week08` CrossEncoder。P(正类) ≥ 0.5 为正类 | 不区分「同一对象」和「有依赖」，也不代替源码数据流 |

## 返回内容是提示词

`tools/messages.py` 统一四条规则：

1. 错误写清发生了什么、为什么、下一步。
2. `empty` 与 `exec_error` / `timeout` 分句。
3. 成功带范围、来源、时间或 checkpoint。
4. 长列表截断并写总数。参数错误给出可复制的示例。

`MESSAGE_STYLE=terse|plain|full` 只改措辞，不改计算。

## 模型接口

对话走 OpenAI 兼容的 tool calling。默认网关是 DeepSeek：`LLM_API_KEY` 或 `DEEPSEEK_API_KEY`，地址 `https://api.deepseek.com`，模型 `deepseek-v4-flash`。密钥不在当前进程里时，循环在第一步就停。

## 评测

见 `eval/EVAL_DESIGN.md`。基础分和可靠分分开报。
