"""LLM 客户端：只依赖 OpenAI 兼容接口，base_url / api_key / model 全部走环境变量。

环境变量（与 week9~week12 作业一致）：
  LLM_API_KEY        必填（也接受 DEEPSEEK_API_KEY 作为别名）
  LLM_BASE_URL       默认 https://api.deepseek.com
  LLM_MODEL          默认 deepseek-v4-flash
  LLM_EXTRA_HEADERS  可选，JSON 字符串，如 '{"X-Key":"..."}'
  LLM_DISABLE_THINKING  设为 1 / true 时关掉思考模式（部分推理模型需要）

为什么要有一个离线脚本模型（make_offline_llm）：
    本作业的全部逻辑（派发、收窄、预算、生命周期、隔离）必须在**没有 Key** 时也能测。
    离线模型不是「假装」：它读 system / task / 工具结果，按固定规则决定调哪个工具，
    返回的 message 结构（content + tool_calls）与真模型完全一样，循环一行都不用改。
    它同时是自测的来源——离线跑出来的数字与真模型应该一致（都来自同一份年报切片）。
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from types import SimpleNamespace

from openai import OpenAI


class LLMConfigError(RuntimeError):
    """缺配置时在启动阶段就报错，而不是跑到一半变成难懂的 401。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError("未配置 API Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）后重试。")
    extra_headers = {}
    raw = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw:
        try:
            extra_headers = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e
    return OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
                  default_headers=extra_headers or None)


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0,
         timeout: float | None = None):
    """单次对话调用，返回 (message, usage)。"""
    client = get_client()
    kwargs = {"model": get_model(), "messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if timeout:
        kwargs["timeout"] = timeout
    if _env_flag("LLM_DISABLE_THINKING"):
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    resp = client.chat.completions.create(**kwargs)
    if not getattr(resp, "choices", None):
        raise RuntimeError("模型返回异常：choices 为空")
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage


# ---------------------------------------------------------------------------
# 离线脚本模型
# ---------------------------------------------------------------------------

def _msg(content: str, calls: list[tuple[str, dict]] | None = None):
    """做一条 assistant 消息 + 一份 usage 计数。"""
    usage = {"prompt": 0, "completion": 0}
    if not calls:
        return SimpleNamespace(content=content, tool_calls=None), usage
    tcs = [SimpleNamespace(
        id=f"call_{i}", type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    ) for i, (name, args) in enumerate(calls)]
    return SimpleNamespace(content=content, tool_calls=tcs), usage


def _tool_names(tools: list[dict] | None) -> list[str]:
    return [t.get("function", {}).get("name") for t in (tools or [])]


def _seen_calls(messages: list[dict]) -> list[tuple[str, dict]]:
    """本次会话里已经发生过的工具调用（从 assistant.tool_calls 里读）。"""
    out: list[tuple[str, dict]] = []
    for m in messages:
        for tc in (m.get("tool_calls") or []):
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            out.append((tc["function"].get("name"), args))
    return out


def _tool_results(messages: list[dict], since_assistant: int = 1) -> list[str]:
    """最近「模型动作之后」拿到的工具结果。"""
    out: list[str] = []
    for m in reversed(messages):
        if m.get("role") == "assistant":
            since_assistant -= 1
            if since_assistant < 0:
                break
            continue
        if m.get("role") == "tool":
            out.append(m.get("content") or "")
    return list(reversed(out))


def _last_user(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content") or ""
    return ""


def make_offline_llm():
    """离线脚本模型：确定性、不联网，调用签名与 chat() 一致。

    三类调用方各走一段脚本（由 system 文本区分）：
      · 子代理（system 含「你是子代理」）      ：取数 → 计算 → 交差
      · 派发者（system 含「你是子代理派发者」）：派子代理 → 查进度/等通知 → 汇总
      · 普通（测试用）                          ：直接自答，不派发
    """

    def llm(messages: list[dict], tools: list[dict] | None = None,
            temperature: float = 0.0, timeout: float | None = None):
        system = (messages[0].get("content") or "") if messages else ""
        if "你是子代理派发者" in system:
            return _parent_script(messages, tools)
        if "你是子代理" in system:
            return _subagent_script(messages, tools)
        return _msg(f"离线回答：{_last_user(messages)}", None)

    llm.offline = True   # subprocess 隔离时把「用离线模型」这个事实一起传下去
    return llm


def _new_inputs(messages: list[dict]) -> list[str]:
    """本轮模型动作之后新进来的内容：工具结果 + 子代理完成通知（user 消息形式）。"""
    out: list[str] = []
    for m in reversed(messages):
        if m.get("role") == "assistant":
            break
        if m.get("role") == "tool":
            out.append(m.get("content") or "")
        elif m.get("role") == "user" and "（子代理完成通知" in (m.get("content") or ""):
            out.append(m["content"])
    return list(reversed(out))


# ---------------------------------------------------------------- 派发者脚本

def _is_completion_notice(text: str) -> bool:
    """完成通知的固定开头是「[子代理 tm-xxx 已完成 · …]」或「[子代理 tm-xxx 超时]」。"""
    return bool(re.search(r"\[子代理 tm-[0-9a-f]+ (已完成|超时|failed|timeout|notified)", text or ""))


def _parent_script(messages: list[dict], tools: list[dict] | None):
    names = _tool_names(tools)
    calls = _seen_calls(messages)
    n_delegate = sum(1 for n, _ in calls if n == "delegate_task")
    notes = _new_inputs(messages)

    # ① 已经收到完成通知：汇总结论。
    # 只认「[子代理 tm-xxx 已完成 …]」这种完成通知格式；
    # wait_subagent 超时的回执（「等到了超时…」）不算完成，不能拿去当结论。
    finishes = [r for r in notes if _is_completion_notice(r)]
    if finishes:
        blocks = []
        for f in finishes:
            lines = f.split("\n", 1)
            blocks.append(lines[1].strip() if len(lines) > 1 else f.strip())
        return _msg("汇总各子代理的结论：\n" + "\n".join(f"- {b}" for b in blocks), None)

    # ①.5 子代理回报「等到了超时」：再 wait_subagent 一次（模型看到超时回执后的正常反应）
    if any(r.startswith("等到了超时") for r in notes) and "wait_subagent" in names:
        return _msg("刚才等超时了，再等一会儿。", [("wait_subagent", {"timeout_s": 30})])

    # ② 还没派过：根据问题派子代理（每个公司一个）
    if n_delegate == 0 and "delegate_task" in names:
        user = _last_user(messages)
        import corpus
        companies = corpus.detect_companies(user) or corpus.companies()
        years = corpus.detect_years(user) or ["2024"]
        want_json = "json" in user.lower()
        make = []
        for c in companies:
            task = f"查 {c} {years[0]} 年的 营业收入、研发投入占营业收入比例，交回简短结论（每条带出处）。"
            args = {"task": task, "role": "researcher", "context_mode": "blank",
                    "output_format": "json" if want_json else "text",
                    "tools": ["lookup_item", "calculate"], "max_steps": 4}
            if want_json:
                args["output_schema"] = {
                    "required": ["company", "items", "source"],
                    "properties": {"company": {"type": "string"},
                                   "items": {"type": "array"},
                                   "source": {"type": "string"}},
                }
            make.append(("delegate_task", args))
        return _msg(f"这是独立的查询，我各派一个子代理并行去查（{', '.join(companies)}）。", make)

    # ③ 已经派了但还没通知：先看一眼进度（不阻塞），再等结果
    if n_delegate and "check_subagent" in names and not any(n == "check_subagent" for n, _ in calls):
        return _msg("子代理还在跑，先查一下进度。", [("check_subagent", {"run_id": ""})])

    # 并发超过上限时：delegate_task 会被拒（「同时最多 N 个子代理在跑」），此时改等通知；
    # 否则模型会卡在「一直想派、一直被拒」的循环里（真模型也会这样）。
    denied = any(r.startswith("未派发：同时最多") for r in notes)
    if n_delegate and "wait_subagent" in names and (
            denied or not any(n == "wait_subagent" for n, _ in calls)):
        return _msg("我需要结果才能继续，等一下子代理。", [("wait_subagent", {"timeout_s": 30})])

    # ④ 兜底：拿上次的观察直接收尾
    tail = notes[-1] if notes else ""
    return _msg(f"（离线派发者收尾）{tail[:400]}", None)


# ---------------------------------------------------------------- 子代理脚本

def _parse_task(system: str) -> dict:
    """从子代理 system 里取回「任务 + 交付格式」。

    system 的形状（agent._role_prompt 生成）：
        你是子代理（深度 1），只负责下面这一件事，做完就交差：
        <task>
        ...
        交付格式：只输出 JSON，不要解释...
    """
    m = re.search(r"做完就交差：\n(.*?)\n\n", system, re.S)
    task = m.group(1).strip() if m else system[:300]
    want_json = "只输出 JSON" in system
    import corpus
    companies = corpus.detect_companies(task) or []
    years = corpus.detect_years(task) or ["2024"]
    company = companies[0] if companies else "太极股份"
    # 行项目从任务文本里挑（不扫描整段 system：规则句会被误命中）。
    # 用「span 包含」去重，而不是「子串」：
    #   「扣非归母净利润」里的「归母净利润」是同一个 span → 只留长的；
    #   「营业收入、研发投入占营业收入比例」是两个独立 span → 两个都要。
    spans: list[tuple[int, int, str]] = []
    for name in corpus.LINE_ITEMS:
        idx = task.find(name)
        while idx >= 0:
            spans.append((idx, idx + len(name), name))
            idx = task.find(name, idx + 1)
    picked: list[str] = []
    for s, e, name in sorted(spans, key=lambda x: (x[0], -(x[1] - x[0]))):
        contained = any(s >= s2 and e <= e2 and (s2, e2) != (s, e) for s2, e2, _ in spans)
        if not contained and name not in picked:
            picked.append(name)
    return {"task": task, "json": want_json, "company": company,
            "year": years[0], "items": picked}


def _subagent_script(messages: list[dict], tools: list[dict] | None):
    import corpus
    system = messages[0].get("content") or ""
    t = _parse_task(system)
    names = _tool_names(tools)
    calls = _seen_calls(messages)
    results = [m.get("content") or "" for m in messages if m.get("role") == "tool"]

    # 已取到的数值：lookup_item 的返回形如「<公司> <年> 年 <标签> = <值>（第 N 页，…）」
    got: dict[str, dict] = {}
    for r in results:
        m = re.search(r"年 (.+?) = (.+?)（第 (\d+) 页", r)
        if m:
            label, value, page = m.group(1), m.group(2), int(m.group(3))
            for key in t["items"]:
                if corpus.LINE_ITEMS[key] == label:
                    got[key] = {"value": value, "page": page, "label": label}
    calced = [r.split(" ")[0] for r in results if re.fullmatch(r"[0-9.+-]+\s+（第.*", r)]

    need_lookup = [it for it in t["items"] if it not in got]
    if need_lookup and "lookup_item" in names:
        it = need_lookup[0]
        return _msg(f"先取 {t['company']} {t['year']} 的「{it}」。",
                    [("lookup_item", {"company": t["company"], "year": t["year"], "item": it})])

    # 没得取（菜单里没这项 / 工具没给）：如实说查不到
    if not t["items"] and not calls:
        if t["json"]:
            return _msg(json.dumps({"company": t["company"], "year": t["year"], "items": [],
                                    "source": "任务里点名的行项目不在菜单里"},
                                   ensure_ascii=False), None)
        return _msg(f"{t['company']} {t['year']} 年：任务里点名的行项目不在行项目菜单里，取不到数。", None)

    # 做一次派生计算：研发投入占营业收入比例 = 研发投入金额 / 营业收入 * 100
    want_ratio = "研发投入占营业收入比例" in t["items"]
    want_calc = (want_ratio and "研发投入金额" in got and "营业收入" in got
                 and not calced and "calculate" in names)
    if want_calc:
        num = got["研发投入金额"]["value"].replace(",", "")
        den = got["营业收入"]["value"].replace(",", "")
        return _msg("数字齐了，按比例公式让计算器算（不心算）。",
                    [("calculate", {"expression": f"{num} / {den} * 100"})])

    # 交差
    if t["json"]:
        items_out = [{"item": k, "value": v["value"], "page": v["page"]} for k, v in got.items()]
        for c in calced:
            items_out.append({"item": "研发投入占营业收入比例（计算）", "value": c, "page": None})
        out = {"company": t["company"], "year": t["year"], "items": items_out,
               "source": "本地年报切片（公司 年份 第N页）"}
        return _msg(json.dumps(out, ensure_ascii=False), None)
    lines = [f"{t['company']} {t['year']} 年「{k}」= {v['value']}（第 {v['page']} 页）"
             for k, v in got.items()]
    for c in calced:
        lines.append(f"研发投入占营业收入比例（计算）= {c}%")
    return _msg("；".join(lines) or "取不到数。", None)