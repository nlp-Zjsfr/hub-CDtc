"""
工具注册表：一处定义 schema，循环只通过 Provider 拿工具。

工具描述（description）不是写给人看的，是写给模型看的：模型完全靠它决定调哪个工具。
所以每个描述都写清三件事——什么时候用它、什么时候**别**用它、返回什么形状。

三个工具的分工：
  read_resume      读简历原文（事实来源，带页码）
  load_skill       取面试技能的正文（流程来源，渐进式披露的第二层）
  read_skill_file  取技能目录里的引用文件（知识库/评分量表/题库，第三层）
"""

from __future__ import annotations

import time

from skills import registry as skill_registry
from tools.resume_reader import ResumeReader

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "read_resume",
            "description": (
                "按页读取候选人的 PDF 简历文字，每页以「[第N页]」开头。"
                "提问前必须先读简历，问题里的经历、数字、页码都要来自这里，不要凭简历标题猜测。"
                "\n用于：拿到某段经历的原话、确认页码、核对技能与项目描述。"
                "\n不要用于：读取面试技能正文 → 用 load_skill。"
                "\n如果返回「没有可提取的文字层」，说明这是扫描件：如实告诉候选人需要可复制文本，"
                "不要编造简历内容。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page_from": {"type": "integer", "description": "起始页，1 起，默认 1。"},
                    "page_to": {"type": "integer", "description": "结束页，含该页；省略或 0 表示读到最后一页。"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": (
                "按名字取一份技能的完整正文（步骤、口径、输出格式、自检）。"
                "技能索引常驻在系统提示里只有一行简介；真正动手前必须先用它把正文取回来照做。"
                "\n用于：开始模拟面试前加载技能正文，确定分轮顺序、按需加载规则与输出格式。"
                "\n不要用于：查简历内容 → 用 read_resume；读技能里的知识库/量表文件 → 用 read_skill_file。"
                "名字要照抄索引里的那个。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "技能名，如 nlp-interview-simulator。"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_skill_file",
            "description": (
                "读取某份技能目录内的引用文件（如 references/nlp-knowledge-base.md）。"
                "技能正文里有一张「按需加载规则」表，写明了哪份文件在哪个时机读——照它读，不要一次性全读。"
                "\n用于：进入技术考察前取知识库、复盘前取评分量表、出编码题时取题库。"
                "\n不要用于：读简历 → 用 read_resume；取技能正文 → 用 load_skill。"
                "\npath 相对该技能目录写，例如 references/evaluation-rubric.md；"
                "要借同项目另一个技能的参考文件时写 ../<技能名>/references/x.md。"
                "只能落在技能根目录内，越界会被拒绝。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "description": "技能名，与 load_skill 用的名字一致。"},
                    "path": {"type": "string", "description": "相对技能根目录的路径，如 references/evaluation-rubric.md。"},
                },
                "required": ["skill", "path"],
            },
        },
    },
]


class ResumeToolProvider:
    """把上面三个工具接到简历对象与技能目录上。实现 ToolProvider 契约。"""

    name = "resume_interview"

    def __init__(self, reader: ResumeReader, skills=None):
        self.reader = reader
        # skills 可注入（测试用）；默认走工程技能目录。
        self.skills = skills or skill_registry

    def openai_tools(self) -> list[dict]:
        # 必须是完整的 OpenAI function-calling schema（外层 {type, function:{...}} 不能省），
        # 少了外层，服务端会报 "body.tools.0.function: Field required"。
        return TOOL_SPECS

    async def call(self, tool_name: str, args: dict) -> dict:
        """执行一次工具调用。永远不返回异常：失败也变成结构化结果。"""
        started = time.perf_counter()

        def done(ok: bool, content: str, error_type: str | None = None) -> dict:
            return {"ok": ok, "content": content, "error_type": error_type,
                    "latency_ms": int((time.perf_counter() - started) * 1000)}

        if tool_name == "read_resume":
            try:
                text = self.reader.read(args.get("page_from", 1), args.get("page_to", 0))
            except Exception as e:                       # 读文件出错也不打断整轮面试
                return done(False, f"读取简历失败：{type(e).__name__}: {e}", "exec_error")
            return done(True, text)

        if tool_name == "load_skill":
            name = str(args.get("name", "")).strip()
            body = self.skills.load(name)
            if not body:
                have = "、".join(s["name"] for s in self.skills.list_skills()) or "（目录为空）"
                return done(False, f"没有名为 {name} 的技能。当前可用：{have}", "empty")
            return done(True, body)

        if tool_name == "read_skill_file":
            name = str(args.get("skill", "")).strip()
            path = str(args.get("path", "")).strip()
            text = self.skills.read_file(name, path)
            if not text:
                return done(False, f"读不到 {name}/{path}（技能或文件不存在，或路径越界）", "empty")
            return done(True, text)

        return done(False, f"没有名为 {tool_name} 的工具", "exec_error")
