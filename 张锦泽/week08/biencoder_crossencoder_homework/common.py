"""数据、指标和两个模型共用的训练流程。数据/指标函数仅依赖标准库。"""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEXT_COLUMNS = (("sentence1", "sentence2"), ("sent1", "sent2"),
                ("text1", "text2"), ("text_a", "text_b"),
                ("question1", "question2"), ("query", "title"))
LABEL_COLUMNS = ("label", "score", "labels", "similarity")


@dataclass(frozen=True)
class PairExample:
    sentence1: str
    sentence2: str
    label: int


def binary_label(value):
    # 不能用 int(0.7)：那会把错误标签静默变成 0。
    if str(value).strip() in {"0", "0.0"}:
        return 0
    if str(value).strip() in {"1", "1.0"}:
        return 1
    raise ValueError(f"标签必须是 0 或 1，实际为 {value!r}")


def resolve_columns(columns, explicit=None):
    columns = set(columns)
    if explicit is not None:
        if len(explicit) != 3 or not all(explicit) or not set(explicit) <= columns:
            raise ValueError(f"指定字段 {explicit} 不完整或不在数据列 {sorted(columns)} 中")
        return tuple(explicit)
    for first, second in TEXT_COLUMNS:
        for label in LABEL_COLUMNS:
            if {first, second, label} <= columns:
                return first, second, label
    raise ValueError(f"无法识别句对/标签列：{sorted(columns)}；请显式指定三个字段")


def normalise_record(record, columns):
    first, second, label = (record[key] for key in columns)
    if not isinstance(first, str) or not first.strip():
        raise ValueError("sentence1 必须是非空字符串")
    if not isinstance(second, str) or not second.strip():
        raise ValueError("sentence2 必须是非空字符串")
    return PairExample(first.strip(), second.strip(), binary_label(label))


def read_tsv(path):
    """读取三列 TSV；接受带/不带表头和 UTF-8 BOM，不跳过错误样本。"""
    path = Path(path)
    examples = []
    columns = None
    first_record = True
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        for row in reader:
            if not row:
                continue
            try:
                if len(row) != 3:
                    raise ValueError("每行应有三列，分隔符必须是真正的 Tab，不能是字面量 \\t")
                if first_record:
                    first_record = False
                    try:
                        columns = resolve_columns(row)
                    except ValueError:
                        columns = None
                    else:
                        header = row
                        continue
                if columns is None:
                    example = normalise_record(dict(zip(("sentence1", "sentence2", "label"), row)),
                                               ("sentence1", "sentence2", "label"))
                else:
                    example = normalise_record(dict(zip(header, row)), columns)
                examples.append(example)
            except ValueError as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
    if not examples:
        raise ValueError(f"数据文件为空：{path}")
    return examples


def write_tsv(path, examples):
    """独占创建文件，拒绝覆盖。csv.writer 会输出真正的 Tab 字节。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("sentence1", "sentence2", "label"))
        for example in examples:
            writer.writerow((example.sentence1, example.sentence2, example.label))


def _metrics_counts(tp, fp, tn, fn):
    count = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": (tp + tn) / count, "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "num_examples": count}


def _validated_scores(labels, scores):
    labels = [binary_label(value) for value in labels]
    scores = [float(value) for value in scores]
    if not labels or len(labels) != len(scores):
        raise ValueError("标签和分数必须非空且长度相同")
    if not all(math.isfinite(value) for value in scores):
        raise ValueError("预测分数包含 NaN 或无穷值")
    return labels, scores


def binary_metrics(labels, scores, threshold=0.5):
    labels, scores = _validated_scores(labels, scores)
    if not math.isfinite(threshold):
        raise ValueError("阈值必须是有限数值")
    predictions = [int(score >= threshold) for score in scores]
    tp = sum(label == 1 and pred == 1 for label, pred in zip(labels, predictions))
    fp = sum(label == 0 and pred == 1 for label, pred in zip(labels, predictions))
    tn = sum(label == 0 and pred == 0 for label, pred in zip(labels, predictions))
    fn = sum(label == 1 and pred == 0 for label, pred in zip(labels, predictions))
    return _metrics_counts(tp, fp, tn, fn)


def choose_threshold(labels, scores):
    """只在验证集调用。按分数组扫描，O(n log n)，相同分数一起处理。"""
    labels, scores = _validated_scores(labels, scores)
    ordered = sorted(zip(scores, labels), reverse=True)
    tp, fp, tn, fn = 0, 0, labels.count(0), labels.count(1)
    best_threshold = math.nextafter(ordered[0][0], math.inf)
    best = _metrics_counts(tp, fp, tn, fn)
    best_key = (best["f1"], best["accuracy"], -abs(best_threshold - 0.5))
    index = 0
    while index < len(ordered):
        threshold = ordered[index][0]
        while index < len(ordered) and ordered[index][0] == threshold:
            if ordered[index][1] == 1:
                tp, fn = tp + 1, fn - 1
            else:
                fp, tn = fp + 1, tn - 1
            index += 1
        metrics = _metrics_counts(tp, fp, tn, fn)
        key = (metrics["f1"], metrics["accuracy"], -abs(threshold - 0.5))
        if key > best_key:
            best_threshold, best, best_key = threshold, metrics, key
    return best_threshold, best


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def require_empty_directory(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"拒绝覆盖已有内容，请指定新的输出目录：{path}")
    path.mkdir(parents=True, exist_ok=True)


def subset(examples, limit, seed):
    if limit < 0:
        raise ValueError("样本数量限制不能为负数")
    if limit and limit < len(examples):
        return random.Random(seed).sample(examples, limit)
    return examples


def examples_sha256(examples):
    content = json.dumps([asdict(item) for item in examples], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class PairCollator:
    def __init__(self, tokenizer, kind, max_length):
        self.tokenizer, self.kind, self.max_length = tokenizer, kind, max_length

    def __call__(self, examples):
        import torch
        first = [item.sentence1 for item in examples]
        second = [item.sentence2 for item in examples]
        options = dict(padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        labels = torch.tensor([item.label for item in examples], dtype=torch.long)
        if self.kind == "biencoder":
            return {"left": self.tokenizer(first, **options),
                    "right": self.tokenizer(second, **options), "labels": labels}
        return {"inputs": self.tokenizer(first, second, **options), "labels": labels}


def make_loader(examples, tokenizer, kind, max_length, batch_size, shuffle=False, seed=42):
    import torch
    from torch.utils.data import DataLoader
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(examples, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=PairCollator(tokenizer, kind, max_length), generator=generator)


def forward_batch(model, batch, kind, device):
    import torch.nn.functional as F
    labels = batch["labels"].to(device)
    if kind == "biencoder":
        left = {key: value.to(device) for key, value in batch["left"].items()}
        right = {key: value.to(device) for key, value in batch["right"].items()}
        scores = model(left, right)
        loss = F.mse_loss(scores, labels.float())
    else:
        inputs = {key: value.to(device) for key, value in batch["inputs"].items()}
        logits = model(**inputs).logits
        loss = F.cross_entropy(logits, labels)
        scores = logits.softmax(dim=-1)[:, 1]
    return loss, scores, labels


def synchronize(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def predict(model, loader, kind, device):
    import torch
    model.eval()
    labels, scores, loss_sum = [], [], 0.0
    with torch.inference_mode():
        # 预热不计时。计时范围包含分词、padding、传输和前向计算，不包含模型加载。
        forward_batch(model, next(iter(loader)), kind, device)
        synchronize(device)
        start = time.perf_counter()
        for batch in loader:
            loss, batch_scores, batch_labels = forward_batch(model, batch, kind, device)
            loss_sum += loss.item() * len(batch_labels)
            labels.extend(batch_labels.cpu().tolist())
            scores.extend(batch_scores.cpu().tolist())
        synchronize(device)
        seconds = time.perf_counter() - start
    return labels, scores, {"loss": loss_sum / len(labels), "eval_seconds": seconds,
                           "pairs_per_second": len(labels) / max(seconds, 1e-12)}


def training_parser(kind):
    parser = argparse.ArgumentParser(description=f"{kind} 中文句对匹配训练/评估")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / kind)
    parser.add_argument("--model-name", default="google-bert/bert-base-chinese")
    parser.add_argument("--revision", default=None, help="可选的模型版本/commit")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "huggingface")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit-train", type=int, default=0, help="0 表示全部；正数为固定种子抽样")
    parser.add_argument("--limit-eval", type=int, default=0, help="分别限制验证集和测试集数量")
    parser.add_argument("--max-steps", type=int, default=0, help="所有 epoch 合计的更新上限；0 不限制")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="从 output-dir/checkpoint 重新加载并评估，不训练")
    return parser


def load_checkpoint(kind, directory, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    directory = Path(directory)
    state = json.loads((directory / "training_state.json").read_text(encoding="utf-8"))
    if state["model"] != kind:
        raise ValueError(f"checkpoint 类型为 {state['model']}，期望 {kind}")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    if kind == "biencoder":
        from biencoder_model import BiEncoder
        model = BiEncoder.from_pretrained(directory, local_files_only=True)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True)
    return model.to(device), tokenizer, state


def run_training(kind, args):
    """训练只看 train/validation；选好 checkpoint 后才读取 test。"""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if kind not in {"biencoder", "crossencoder"}:
        raise ValueError(f"未知模型类型：{kind}")
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.max_length < 4:
        raise ValueError("epochs、batch-size、threads 必须为正整数，max-length 至少为 4")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning-rate 必须为正的有限数值")
    if min(args.limit_train, args.limit_eval, args.max_steps) < 0:
        raise ValueError("样本数和步数限制不能为负数")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请使用 --device cpu")
    output = args.output_dir.resolve()
    checkpoint = output / "checkpoint"

    if args.eval_only:
        model, tokenizer, state = load_checkpoint(kind, checkpoint, device)
    else:
        train_data = subset(read_tsv(args.data_dir / "train.tsv"), args.limit_train, args.seed)
        val_data = subset(read_tsv(args.data_dir / "validation.tsv"), args.limit_eval, args.seed)
        if {item.label for item in train_data} != {0, 1}:
            raise ValueError("训练集必须同时包含标签 0 和 1")
        require_empty_directory(output)
        options = dict(cache_dir=str(args.cache_dir), local_files_only=args.local_files_only,
                       trust_remote_code=False)
        if args.revision:
            options["revision"] = args.revision
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, **options)
        if kind == "biencoder":
            from biencoder_model import BiEncoder
            model = BiEncoder.from_pretrained(args.model_name, **options)
            config = model.encoder.config
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model_name, num_labels=2, problem_type="single_label_classification", **options)
            config = model.config
        max_positions = getattr(config, "max_position_embeddings", args.max_length)
        if args.max_length > max_positions:
            raise ValueError(f"max-length={args.max_length} 超过模型上限 {max_positions}")
        model.to(device)
        train_loader = make_loader(train_data, tokenizer, kind, args.max_length,
                                   args.batch_size, shuffle=True, seed=args.seed)
        val_loader = make_loader(val_data, tokenizer, kind, args.max_length, args.batch_size)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        history, best_key, steps = [], (-1.0, -1.0), 0
        synchronize(device)
        start = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum, count = 0.0, 0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss, _, labels = forward_batch(model, batch, kind, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"训练损失不为有限值：epoch={epoch}, step={steps}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                steps += 1
                loss_sum += loss.item() * len(labels)
                count += len(labels)
                if args.max_steps and steps >= args.max_steps:
                    break
            labels, scores, val_timing = predict(model, val_loader, kind, device)
            threshold, val_metrics = choose_threshold(labels, scores)
            entry = {"epoch": epoch, "step": steps, "train_loss": loss_sum / count,
                     "validation": {**val_metrics, **val_timing}, "threshold": threshold}
            history.append(entry)
            print(json.dumps({"model": kind, **entry}, ensure_ascii=False), flush=True)
            key = (val_metrics["f1"], val_metrics["accuracy"])
            if key > best_key:
                best_key = key
                checkpoint.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(checkpoint)
                tokenizer.save_pretrained(checkpoint)
                state = {"model": kind, "base_model": args.model_name,
                         "revision": args.revision or getattr(config, "_commit_hash", None),
                         "seed": args.seed, "max_length": args.max_length, "threshold": threshold,
                         "best_epoch": epoch, "best_step": steps, "validation": val_metrics,
                         "train_examples": len(train_data), "validation_examples": len(val_data),
                         "train_sha256": examples_sha256(train_data),
                         "validation_sha256": examples_sha256(val_data),
                         "arguments": {key: str(value) if isinstance(value, Path) else value
                                       for key, value in vars(args).items()}}
                write_json(checkpoint / "training_state.json", state)
            write_json(output / "history.json", history)
            if args.max_steps and steps >= args.max_steps:
                break
        synchronize(device)
        state = json.loads((checkpoint / "training_state.json").read_text(encoding="utf-8"))
        state.update(fit_seconds=time.perf_counter() - start, trained_steps=steps)
        write_json(checkpoint / "training_state.json", state)
        # 必须从磁盘加载最佳权重，不能直接拿最后一个 epoch 的内存模型做测试。
        del optimizer, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model, tokenizer, state = load_checkpoint(kind, checkpoint, device)

    test_data = subset(read_tsv(args.data_dir / "test.tsv"), args.limit_eval, state["seed"])
    test_loader = make_loader(test_data, tokenizer, kind, state["max_length"], args.batch_size)
    labels, scores, timing = predict(model, test_loader, kind, device)
    metrics = binary_metrics(labels, scores, state["threshold"])
    result = {"model": kind, "base_model": state["base_model"], "device": str(device),
              "seed": state["seed"], "max_length": state["max_length"], "batch_size": args.batch_size,
              "best_epoch": state["best_epoch"], "best_step": state["best_step"],
              "trained_steps": state["trained_steps"], "threshold": state["threshold"],
              "train_examples": state["train_examples"], "validation_examples": state["validation_examples"],
              "fit_seconds": state["fit_seconds"], "checkpoint": str(checkpoint),
              "data_dir": str(args.data_dir.resolve()), "test_sha256": examples_sha256(test_data),
              "train_sha256": state["train_sha256"], "validation_sha256": state["validation_sha256"],
              **metrics, **timing}
    if not args.eval_only:
        write_json(output / "metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result
