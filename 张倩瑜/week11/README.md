# 信用风险 / 市场风险 · 血缘技能与 harness

按第 11 讲的渐进式披露：技能索引每轮常驻，正文只在问题命中触发词后注入。工具来自第 9 周血缘与第 10 周监管检索/关系图。本目录不做长期记忆。

## 运行

```powershell
cd C:\Users\Qiany\hub-CDtc\张倩瑜\week11
python -m skills.test_registry
python main.py --probe
python main.py --assemble "BlackScholesPricer 的 priceValue 里，变量 spot 从哪来？"
```

对话需要当前进程里有 `LLM_API_KEY` 或 `DEEPSEEK_API_KEY`：

```powershell
$env:LLM_API_KEY = "<deepseek key>"
python main.py "BlackScholesPricer 的 priceValue 里，变量 spot 从哪来？"
python main.py --harness
```

`--harness` 会跑三道题，轨迹写到 `outputs/`。
