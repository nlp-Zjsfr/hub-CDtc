"""
不调用真实大模型的管线自测。

把 common.llm_client.chat 换成一个脚本化的假模型，就能在不花钱的条件下验证：
  - 技能索引确实被拼进 system（渐进式披露的第一层）
  - 工具清单确实是给模型的那两个
  - 循环能执行一次工具调用并把结果回填成 tool 消息
  - 扫描件（无文字层）会如实说明，而不是编造经历
"""

import asyncio
import tempfile
import types
import unittest
from pathlib import Path

import pymupdf

from common import llm_client
from harness.context import ContextManager, Turn
from harness.react import run_agent
from skills import registry as skill_registry
from tools.registry import ResumeToolProvider
from tools.resume_reader import ResumeReader

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "examples" / "sample.pdf"


class _TC:
    """假的 tool_call，形状与 openai SDK 返回的一致。"""

    def __init__(self, name, arguments="{}", id="call_1"):
        self.id = id
        self.function = types.SimpleNamespace(name=name, arguments=arguments)


class _Msg:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


def _scripted(replies):
    """返回一个假的 llm_client.chat：按顺序吐出预设回复，并记录它看到的入参。"""
    seen = {"systems": [], "tools": []}

    def fake_chat(messages, tools=None, temperature=0.0, timeout=None):
        seen["systems"].append(messages[0]["content"])
        seen["tools"].append([t["function"]["name"] for t in tools] if tools else [])
        return replies.pop(0), {"prompt": 1, "completion": 1}

    return fake_chat, seen


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self._real_chat = llm_client.chat

    def tearDown(self):
        llm_client.chat = self._real_chat      # 每个用例后还原，避免相互污染

    # ── 技能层 ──────────────────────────────────────────────────────────
    def test_skill_index_and_body(self):
        names = [s["name"] for s in skill_registry.list_skills()]
        self.assertIn("resume-interviewer", names)
        self.assertIn("nlp-interview-simulator", names)

        index = skill_registry.index_block()
        # 索引只放简介，正文（步骤/输出格式）不在里面
        self.assertIn("resume-interviewer", index)
        self.assertIn("nlp-interview-simulator", index)
        self.assertNotIn("## 步骤", index)

        body = skill_registry.load("resume-interviewer")
        self.assertIn("## 步骤", body)
        self.assertIn("复盘", body)

        nlp = skill_registry.load("nlp-interview-simulator")
        self.assertIn("按需加载规则", nlp)
        self.assertIn("技术原理", nlp)

    def test_unknown_skill_returns_empty(self):
        self.assertEqual(skill_registry.load("no-such-skill"), "")

    # ── 引用层（第三层披露）──────────────────────────────────────────────
    def test_read_skill_reference_file(self):
        rubric = skill_registry.read_file("nlp-interview-simulator",
                                          "references/evaluation-rubric.md")
        self.assertIn("实验设计与评估", rubric)

        # 跨技能读：通用简历技能借用 NLP 技能的题库（路径相对本技能目录）
        bank = skill_registry.read_file("resume-interviewer",
                                        "../nlp-interview-simulator/references/coding-challenges.md")
        self.assertIn("实操题", bank)

    def test_reference_read_is_contained_in_skill_dir(self):
        # 越界路径必须被拦掉，否则一句话就能读走别处的文件
        self.assertEqual(skill_registry.read_file("resume-interviewer", "../../../README.md"), "")
        self.assertEqual(skill_registry.read_file("resume-interviewer", "references/nope.md"), "")
        self.assertEqual(skill_registry.read_file("no-such-skill", "references/x.md"), "")

    # ── 简历层 ──────────────────────────────────────────────────────────
    def test_resume_reader_pages(self):
        reader = ResumeReader(SAMPLE)
        self.assertTrue(reader.has_text)
        page1 = reader.read(1, 1)
        self.assertIn("[第1页]", page1)
        self.assertIn("订单列表", page1)

    def test_scanned_pdf_without_text_layer(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "blank.pdf"
            with pymupdf.open() as doc:
                doc.new_page()
                doc.save(path)
            reader = ResumeReader(path)
            self.assertFalse(reader.has_text)
            self.assertIn("文字层", reader.read(1, 1))

    # ── 循环层 ──────────────────────────────────────────────────────────
    def test_loop_injects_skill_index_and_tools(self):
        fake, seen = _scripted([_Msg(content="收到")])
        llm_client.chat = fake
        provider = ResumeToolProvider(ResumeReader(SAMPLE))
        traj = asyncio.run(run_agent(
            "开始面试", provider, max_steps=3,
            skills_index=skill_registry.index_block(),
            system_prompt="你是面试官。"))
        self.assertIn("resume-interviewer", seen["systems"][0])
        self.assertEqual(set(seen["tools"][0]),
                         {"read_resume", "load_skill", "read_skill_file"})
        self.assertEqual(traj.final_answer, "收到")

    def test_loop_executes_tool_and_backfills(self):
        # 第一次：模型要读简历；第二次：模型给出问题
        fake, _ = _scripted([
            _Msg(tool_calls=[_TC("read_resume", '{"page_from": 1, "page_to": 1}')]),
            _Msg(content="【第 1 轮 · 项目深挖】\n你亲自做了哪些改动？"),
        ])
        llm_client.chat = fake
        provider = ResumeToolProvider(ResumeReader(SAMPLE))
        traj = asyncio.run(run_agent("开始面试", provider, max_steps=4))

        self.assertEqual([s.tool for s in traj.steps], ["read_resume"])
        self.assertTrue(traj.steps[0].ok)
        self.assertIn("第 1 轮", traj.final_answer)
        # 工具结果以 tool 消息回填，正文里带着页码
        tool_turns = [t for t in traj.raw_turns if t.role == "tool"]
        self.assertEqual(len(tool_turns), 1)
        self.assertIn("[第1页]", tool_turns[0].content)
        self.assertTrue(tool_turns[0].tool_call_id)

    # ── 上下文层 ────────────────────────────────────────────────────────
    def test_truncate_drops_old_but_keeps_user(self):
        cm = ContextManager(budget=200, reserve=0, threshold=0.5, strategy="truncate")
        history = [
            Turn("user", "开始面试"),
            Turn("assistant", "问题" * 200),
            Turn("user", "我的回答"),
            Turn("assistant", "追问" * 200),
        ]
        messages, ledger = cm.build(system="s", history=history)
        self.assertTrue(ledger.compacted)
        roles = [m["role"] for m in messages]
        # 用户原话不丢；最早那条过长的 assistant 被拿掉
        self.assertEqual(roles.count("user"), 2)
        self.assertEqual(ledger.blocks[-1].name, "history")

    # ── 工具执行层 ──────────────────────────────────────────────────────
    def test_provider_dispatch(self):
        provider = ResumeToolProvider(ResumeReader(SAMPLE))
        ok = asyncio.run(provider.call("load_skill", {"name": "resume-interviewer"}))
        self.assertTrue(ok["ok"])
        self.assertIn("## 步骤", ok["content"])

        bad = asyncio.run(provider.call("load_skill", {"name": "nope"}))
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error_type"], "empty")

        missing = asyncio.run(provider.call("read_resume", {"page_from": 1, "page_to": 0}))
        self.assertTrue(missing["ok"])

        ref = asyncio.run(provider.call("read_skill_file",
                                       {"skill": "nlp-interview-simulator",
                                        "path": "references/nlp-knowledge-base.md"}))
        self.assertTrue(ref["ok"])
        self.assertIn("追问链", ref["content"])

        bad_ref = asyncio.run(provider.call("read_skill_file",
                                           {"skill": "nlp-interview-simulator",
                                            "path": "../../README.md"}))
        self.assertFalse(bad_ref["ok"])
        self.assertEqual(bad_ref["error_type"], "empty")


if __name__ == "__main__":
    unittest.main(verbosity=2)
