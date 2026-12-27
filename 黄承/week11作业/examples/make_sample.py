"""重建教学用 PDF；不需要系统字体或外部简历。

两份虚构简历：后端（sample.pdf）与 NLP（sample_nlp.pdf），都用于课程演示。
"""

from pathlib import Path

import pymupdf

TITLE, SUB, H, NAME, BODY = 25, 11, 17, 13, 12

BACKEND_PAGES = [
    [
        (90, TITLE, "林晨  |  后端开发工程师"),
        (127, SUB, "虚构简历，仅用于课程演示"),
        (215, H, "项目经历"),
        (252, NAME, "订单查询服务"),
        (280, BODY, "负责订单列表慢查询优化，设计覆盖索引，降低高峰期查询延迟。"),
        (308, BODY, "使用请求回放比较索引调整前后的读写性能。"),
        (398, H, "技能"),
        (433, BODY, "数据库索引、接口测试、服务监控、性能分析"),
    ],
]

NLP_PAGES = [
    [
        (90, TITLE, "周宁  |  NLP 算法工程师"),
        (127, SUB, "虚构简历，仅用于课程演示"),
        (215, H, "项目经历"),
        (252, NAME, "中文长文摘要服务"),
        (280, BODY, "负责检索增强摘要链路中的切分与重排，评测集召回率从 61% 提升到 74%。"),
        (308, BODY, "对比了 256 与 512 两种切分长度，并对结果做了人工抽检。"),
    ],
    [
        (90, NAME, "金融公告要素抽取"),
        (118, BODY, "用 LoRA 微调中文预训练模型，抽取公告中的主体、金额与日期三类要素。"),
        (146, BODY, "低置信样本回退到人工复核，按实体级 F1 评估。"),
        (236, H, "技能"),
        (271, BODY, "Transformer、LoRA 微调、检索与重排、序列标注、评估指标设计"),
    ],
]


def _build(path: Path, pages: list[list[tuple]]) -> None:
    with pymupdf.open() as doc:
        for lines in pages:
            page = doc.new_page(width=595, height=842)
            for y, size, text in lines:
                page.insert_text((50, y), text, fontsize=size, fontname="china-s",
                                 color=(0.08, 0.2, 0.3))
        doc.save(path)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    _build(here / "sample.pdf", BACKEND_PAGES)
    _build(here / "sample_nlp.pdf", NLP_PAGES)
    print("已重建 sample.pdf 与 sample_nlp.pdf")
