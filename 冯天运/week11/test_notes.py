import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import harness
from main import page_range
from study_notes import read_source, save


class NotesTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="week11-notes-")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "课程.md"
        self.source.write_text("# 记忆\n按需读取正文。\n\n# 技能\n先加载索引。\n", "utf8")
        trace = redirect_stdout(StringIO())
        trace.__enter__()
        self.addCleanup(trace.__exit__, None, None, None)

    def test_miss_does_not_load(self):
        with patch("harness.load") as load:
            self.assertIsNone(harness.run(self.folder / "不存在.txt", "你好"))
            load.assert_not_called()

    def test_offline(self):
        with patch("study_notes.explain") as model:
            result = harness.run(self.source, "复习")
            model.assert_not_called()
        self.assertIn("第 2–2 行", result)
        self.assertIn("第 5–5 行", result)
        self.assertIn("按需读取正文", result)
        self.assertIn("<details>", result)

    def test_skill_controls_output(self):
        path = self.folder / "study_notes" / "SKILL.md"
        path.parent.mkdir()
        original = Path(__file__).parent / "skills" / "study_notes" / "SKILL.md"
        path.write_text(original.read_text("utf8").replace('"questions": 5', '"questions": 1'), "utf8")
        result = harness.run(self.source, "学习笔记", root=self.folder)
        self.assertEqual(result.count("<details>"), 1)

    def test_save_does_not_overwrite(self):
        one = save("批注", self.folder, "学习")
        two = save("重跑", self.folder, "学习")
        self.assertNotEqual(one, two)
        self.assertEqual(one.read_text("utf8"), "批注")

    def test_slide_order(self):
        ppt = self.folder / "测试.pptx"
        with ZipFile(ppt, "w") as z:
            z.writestr("ppt/presentation.xml", '<p xmlns:r="rel"><sldIdLst><sldId r:id="b"/><sldId r:id="a"/></sldIdLst></p>')
            z.writestr("ppt/_rels/presentation.xml.rels", '<rels><r Id="a" Target="slides/1.xml"/><r Id="b" Target="slides/2.xml"/></rels>')
            for n in (1, 2):
                z.writestr(f"ppt/slides/{n}.xml", f"<s><p><t>标题{n}</t></p><p><t>正文</t></p></s>")
        section, = read_source(ppt, page_range("1"))
        self.assertEqual((section.ref, section.title), ("第 1 页", "标题2"))
        with self.assertRaises(ValueError):
            read_source(ppt, (1, 3))

    def test_txt(self):
        src = self.folder / "课堂.txt"
        src.write_text("总结：索引只保留名称和用途，需要时再加载正文。", "utf8")
        self.assertIn("补全", harness.run(src, "复习"))

    def test_empty(self):
        self.source.write_text("# 没有正文", "utf8")
        with self.assertRaises(ValueError):
            harness.run(self.source, "整理笔记")

    def test_model_prompt(self):
        with patch("study_notes.explain", return_value={
                "explanation": "测试讲解", "question": "题目", "answer": "参考", "evidence": "示例原文"}) as model:
            result = harness.run(self.source, "复习", model="demo")
            self.assertIn("只使用本批材料", model.call_args.args[1])
            self.assertIn("测试讲解", result)
            self.assertEqual(model.call_count, 2)

    @patch("study_notes.build_opener")
    def test_model_evidence(self, opener):
        line = "技能索引每轮只需要几十个 tokens。"
        self.source.write_text(line, "utf8")
        for quote, explanation, accepted in [
                ("材料中不存在的引用内容", "节省开销", False),
                (line, "提高人的记忆能力", False),
                (line, "降低上下文开销", True)]:
            obj = {"explanation": explanation, "question": "为什么？",
                   "answer": "索引更短。", "evidence": quote}
            data = {"message": {"content": json.dumps(obj)}}
            opener.return_value.open.return_value.__enter__.return_value = StringIO(json.dumps(data))
            notes = harness.run(self.source, "复习", model="demo")
            self.assertEqual("**通俗讲解**" in notes, accepted)
            self.assertIn(line, notes)


if __name__ == "__main__":
    unittest.main()
