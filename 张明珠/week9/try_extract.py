import sys
sys.path.insert(0, ".")
from tools.registry import dispatch

text = sys.argv[1] if len(sys.argv) > 1 else "公司拟回购1200万股，交易金额约1.2亿元，占总股本的3.5%。"
r = dispatch("extract_events", {"text": text})
print(r["ok"], r["error_type"], f"{r['latency_ms']}ms")
print(r["content"])

for ev in (r["data"] or {}).get("events", []):
    print("类型:", ev["type"], "| 触发词:", ev["trigger"])
    for a in ev["args"]:
        ok = text[a["start"]:a["end"]] == a["text"]
        print(f"  {a['role']}: {a['text']}  [{a['source']}]  span对齐={ok}")