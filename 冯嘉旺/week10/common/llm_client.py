import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def get_api_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    path = Path(__file__).resolve().parent.parent / ".env"
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeError) as exc:
        raise RuntimeError("无法读取 .env，请检查文件权限和 UTF-8 编码。") from exc
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == "DEEPSEEK_API_KEY":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1].strip()
            return value
    return ""


def post_json(url, payload):
    key = get_api_key()
    if not key:
        raise RuntimeError("请在 .env 中填写 DEEPSEEK_API_KEY。")
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"DeepSeek 请求失败（HTTP {exc.code}），请检查密钥、余额及配置。"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError("连接 DeepSeek 失败或超时，请检查网络。") from exc
    except ValueError as exc:
        raise RuntimeError("DeepSeek 返回的数据不是有效 JSON。") from exc
    if not isinstance(data, dict) or data.get("error"):
        raise RuntimeError("DeepSeek 返回错误或响应格式不正确。")
    return data


def chat(messages, tools=None, tool_choice=None):
    payload = {"model": "deepseek-flash", "messages": messages, "stream": False}
    if tools:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    data = post_json("https://api.deepseek.com/chat/completions", payload)
    try:
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError("模型输出被截断，请重试或缩短问题。")
        return choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("模型响应格式不正确。") from exc
