"""
本地语义模型加载器。

用的就是 week8 文本匹配项目（../code）训练产出的 BiEncoder checkpoint：
它把「两句是不是一个意思」这件事变成了可复现的句向量余弦值——
这正好是客服场景里最确定、最该交给工具来做的一类活：
「用户这句话，最像知识库里的哪一条 / 最像哪个意图 / 这几条反馈是不是同一件事」。

设计要点：
  - 懒加载 + 进程内缓存：模型只在第一次用到时加载，之后复用；
  - torch / transformers 都在函数内 import：环境里没装也不会把整个 tools 包带崩；
  - checkpoint 里存着训练时的结构参数（pool / 层数 / max_length）与最优阈值，
    一律按它复原，绝不写死——写死会导致 load_state_dict 失败或阈值口径不一致。
"""

import importlib.util
import os
import threading
from pathlib import Path

# tokenizer 的 Rust 并行线程与 PyTorch/CUDA 冲突会在 Windows 上触发原生崩溃（0xC0000005），
# 必须在导入模型之前关掉。
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# res/tools/matcher.py -> res -> week8作业
RES_DIR = Path(__file__).resolve().parents[1]
WEEK8 = RES_DIR.parent
MATCH_PROJECT = WEEK8 / "code"
MODEL_PY = MATCH_PROJECT / "common" / "model.py"

# 默认用 LCQMC（通用口语域）训练的那个 BiEncoder-cosine：客服用户的口语问法
# 与它更接近。想换金融域（BQ）或别的基模，设环境变量 KB_MODEL_CKPT 即可。
DEFAULT_CKPT = MATCH_PROJECT / "outputs" / "checkpoints" / "biencoder_cosine_lcqmc_roberta_best.pt"

# 候选文本上限：再多就分批，否则一次前向的显存/耗时不可控，返回也会顶爆上下文。
MAX_TEXTS = 128

_LOCK = threading.Lock()
_BUNDLE: dict | None = None
_ERROR: Exception | None = None


def ckpt_path() -> Path:
    env = (os.getenv("KB_MODEL_CKPT") or "").strip()
    return Path(env) if env else DEFAULT_CKPT


def _do_load() -> dict:
    if not MODEL_PY.exists():
        raise FileNotFoundError(f"找不到模型定义文件 {MODEL_PY}")
    ckpt = ckpt_path()
    if not ckpt.exists():
        raise FileNotFoundError(f"找不到 checkpoint {ckpt}")

    import torch
    from transformers import BertTokenizer

    # 按文件路径加载 ../code/common/model.py。
    # 不能写 `from common.model import ...`：res 自己也有一个 common 包（llm_client /
    # trajectory），同名会解析到错的那个。用唯一模块名绕开这一层。
    spec = importlib.util.spec_from_file_location("_w8_kb_model", MODEL_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    saved = state.get("args", {}) or {}
    bert_path = saved.get("bert_path")
    if not bert_path:
        raise ValueError("checkpoint 中没有 bert_path，无法复原模型结构")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = mod.BiEncoder(
        bert_path,
        pool=saved.get("pool", "mean"),
        num_hidden_layers=saved.get("num_hidden_layers"),
    )
    model.load_state_dict(state["state_dict"])
    model.eval().to(device)

    return {
        "torch": torch,
        "model": model,
        "tokenizer": BertTokenizer.from_pretrained(bert_path),
        "threshold": float(state.get("threshold", 0.5)),
        "max_length": int(saved.get("max_length", 64)),
        "label": Path(ckpt).stem,
        "device": device,
    }


def load_bundle() -> dict:
    """返回模型套件；第一次调用时加载，失败会被记住并抛出可读异常。"""
    global _BUNDLE, _ERROR
    if _BUNDLE is not None:
        return _BUNDLE
    with _LOCK:
        if _BUNDLE is not None:
            return _BUNDLE
        if _ERROR is not None:
            raise _ERROR
        try:
            _BUNDLE = _do_load()
        except Exception as e:  # 依赖缺失 / 文件缺失 / 权重不匹配，统一记住
            _ERROR = e
            raise
    return _BUNDLE


def warm_up() -> bool:
    """
    在事件循环启动前先把模型（连同 torch / transformers 的 C 扩展）加载好。

    Windows 下在事件循环里首次 import C 扩展可能死锁，服务启动时预加载即可绕开。
    """
    try:
        load_bundle()
        return True
    except Exception:
        return False


def encode(texts) -> "object":
    """把一批文本编码成 L2 归一化句向量 [N, H]（归一化后点积 == 余弦相似度）。"""
    bundle = load_bundle()
    torch = bundle["torch"]
    enc = bundle["tokenizer"](
        list(texts),
        padding=True,
        truncation=True,
        max_length=bundle["max_length"],
        return_tensors="pt",
    )
    enc = {k: v.to(bundle["device"]) for k, v in enc.items()
           if k in ("input_ids", "attention_mask", "token_type_ids")}
    with torch.no_grad():
        return bundle["model"].encode(**enc)


def cfg() -> dict:
    """当前使用的模型口径（阈值 / 名称 / 设备），写进工具返回，避免事后不知道用的哪档。"""
    bundle = load_bundle()
    return {
        "label": bundle["label"],
        "threshold": bundle["threshold"],
        "max_length": bundle["max_length"],
        "device": bundle["device"],
    }
