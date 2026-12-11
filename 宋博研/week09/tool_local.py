"""把 week09 的句对匹配模型接成一个本地 function tool。"""

from pathlib import Path

from semantic_match import TOOL_SCHEMA
from semantic_match.tools import TOOL_NAME, MAX_PAIRS

from .registry import ToolSpec


class SemanticMatchTool:
    """进程内单例：权重 226 MB，只加载一次。"""

    name = TOOL_NAME
    source = "local"
    _model = None

    def __init__(self, model_dir=None):
        self.model_dir = Path(model_dir) if model_dir else None

    def model(self):
        if self._model is None:
            from semantic_match import SemanticMatchModel
            from semantic_match.model import DEFAULT_MODEL_DIR
            self._model = SemanticMatchModel(self.model_dir or DEFAULT_MODEL_DIR)
        return self._model

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=TOOL_SCHEMA["name"],
            description=TOOL_SCHEMA["description"],
            input_schema=TOOL_SCHEMA["input_schema"],
            source=self.source,
            handler=self,
        )

    def __call__(self, args):
        raw = args.get("pairs")
        if not isinstance(raw, list) or not raw:
            raise ValueError("pairs 必须是非空数组")
        if len(raw) > MAX_PAIRS:
            raise ValueError(f"pairs 最多 {MAX_PAIRS} 组，收到 {len(raw)} 组")
        pairs = []
        for i, item in enumerate(raw):
            s1, s2 = item["sentence1"], item["sentence2"]
            if not isinstance(s1, str) or not isinstance(s2, str):
                raise ValueError(f"pairs[{i}] 的 sentence1/sentence2 必须是字符串")
            if not s1.strip() or not s2.strip():
                raise ValueError(f"pairs[{i}] 的句子不能为空")
            pairs.append((s1.strip(), s2.strip()))

        results = self.model().predict(pairs)
        return {
            "model": "crossencoder-rbt6-lcqmc",
            "threshold": 0.5,
            "results": results,
        }
