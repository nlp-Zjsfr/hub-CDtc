# Data Lineage Finder

找 credit risk / market risk 的数据血缘。Agent 选择工具，页面按步显示参数、观察和最终回答。

源码仓库是 [damianhoward/risk-engine](https://github.com/damianhoward/risk-engine)（已放在 `vendor/risk-engine`）。它是权益期权的市场风险引擎。贷款 EAD、PD、LGD 不在这份源码里，只在第 8 周语义目录中作为业务词表。

## 模型接口

默认走 DeepSeek。`LLM_API_KEY`（或 `DEEPSEEK_API_KEY`）要设在**启动进程的那个终端**里。没设 `LLM_BASE_URL` / `LLM_MODEL` 时，用 `https://api.deepseek.com` 和 `deepseek-v4-flash`。

```powershell
$env:LLM_API_KEY = "<deepseek key>"
python main.py "BlackScholesPricer 的 priceValue 里，变量 spot 从哪来？"
```

没有密钥时仍然可以：

- `python main.py --probe` 直接看四个工具的返回
- 网页打开「离线样例」看轨迹卡片（工具按问题关键词调用，不是模型选的）
- `python agent_eval/judge/selftest.py` 检查判分器

## 工具

| 工具 | CLI | 作用 |
|---|---|---|
| `joern_dataflow` | `flow --class BlackScholesPricer --method priceValue --variable spot` | 一个 class 内的变量数据流。必须有 class。本机没有 Joern 时结果标明 `local-def-use` |
| `extract_code_entities` | `extract --class MarketData` 或 `extract --text "..."` | 第 7 周 BERT 抽血缘事件，并附上 Kotlin 结构清单 |
| `semantic_embed` | `embed --text "..." --top-k 5` | 第 8 周 BiEncoder 召回 |
| `verify_dependency` | `verify --left "..." --right "..."` | 第 8 周 CrossEncoder 判定 |

工具返回就是下一步的提示：错误写明原因和下一步，`empty` 和调用失败分开，成功带出来源和范围，长列表会截断。

## 运行

```powershell
cd C:\Users\Qiany\hub-CDtc\张倩瑜\week09
python main.py --probe
python main.py "BlackScholesPricer 的 priceValue 里，变量 spot 从哪来？" --mode function_call
python main.py "MarketData 有哪些字段？" --mode cli
uvicorn service.app:app --host 127.0.0.1 --port 8021
```

浏览器打开 http://127.0.0.1:8021 。Function Call 与 CLI 共用同一条轨迹格式。

Joern 装好后设置 `JOERN_HOME`。没装时不要把 `local-def-use` 说成 CPG。若必须失败而不是降级，设置 `JOERN_REQUIRE=1`。

## 评测

```powershell
python agent_eval/judge/selftest.py
python eval/run_stage_eval.py --mode function_call
```

指标见 `eval/EVAL_DESIGN.md`。基础分是 L1 与 L2 的平均，可靠分是 L3 与 L4 的平均。

第 7 周 checkpoint：`week07/outputs/l2_bert.pt`。第 8 周：`week08/outputs/checkpoints/biencoder_cosine_best.pt` 与 `crossencoder_best.pt`。
