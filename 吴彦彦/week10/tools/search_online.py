"""
联网搜索工具：提供在线查找的功能
输入：用户问题
输入：问题的回答
"""
import os
import time
from openai import OpenAI

client = OpenAI(
    api_key = os.getenv("LLM_API_KEY"),
    base_url = "https://api.deepseek.com"
)

def web_search(query: str):
    start_time = time.time()
    try:
        resp = client.chat.completions.create(
            model="deepseek-flash",
            tools=[
                {"type": "deepseek_web_search"}
            ],
            messages=[
                {"role": "user", "content": query}
            ],
            stream=False,
            extra_body={
                "thinking": {"type": "disabled"}
            }
        )
        # print(resp)
        return {
            "ok": True,
            "content": resp.choices[0].message.content,
            "latency_ms": int(time.time() - start_time) * 1000,
            "error_type": None
        }
    except Exception as e:
        return {
            "ok": False,
            "content": f"工具调用异常：{str(e)}",
            "latency_ms": int(time.time() - start_time) * 1000,
            "error_type": type(e).__name__
        }
