"""将 Hugging Face 上的 LCQMC 规范化为三个独立 TSV，拒绝覆盖已有文件。"""

import argparse
import hashlib
from pathlib import Path

from common import (ROOT, normalise_record, require_empty_directory, resolve_columns,
                    subset, write_json, write_tsv)

LCQMC_REVISION = "17f9b096f80380fce5ed12a9be8be7784b337daf"


def convert_records(records, columns=None):
    if columns is None:
        columns = resolve_columns(records.column_names)
    converted = []
    for index, record in enumerate(records):
        try:
            converted.append(normalise_record(record, columns))
        except (ValueError, KeyError) as error:
            raise ValueError(f"第 {index + 1} 条记录无效：{error}") from error
    if not converted:
        raise ValueError("数据 split 为空")
    return converted


def resolve_splits(dataset):
    result = {}
    for target, aliases in {"train": ("train",), "validation": ("validation", "dev", "valid"),
                            "test": ("test",)}.items():
        source = next((name for name in aliases if name in dataset), None)
        if source is None:
            raise ValueError(f"缺少 {target} split；实际为 {list(dataset)}。不会用 test 代替验证集。")
        result[target] = source
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", default="C-MTEB/LCQMC")
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "lcqmc")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "datasets")
    parser.add_argument("--sentence1-key")
    parser.add_argument("--sentence2-key")
    parser.add_argument("--label-key")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-validation", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    explicit = (args.sentence1_key, args.sentence2_key, args.label_key)
    if any(explicit) and not all(explicit):
        parser.error("自定义列名时必须同时提供 sentence1-key、sentence2-key 和 label-key")
    if min(args.limit_train, args.limit_validation, args.limit_test) < 0:
        parser.error("样本数限制不能为负数")
    require_empty_directory(args.output_dir)
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise SystemExit("缺少 datasets，请先安装 requirements.txt 中的依赖") from error
    revision = args.revision or (LCQMC_REVISION if args.dataset_name == "C-MTEB/LCQMC" else "main")
    dataset = load_dataset(args.dataset_name, name=args.dataset_config, revision=revision,
                           cache_dir=str(args.cache_dir))
    mapping = resolve_splits(dataset)
    prepared, manifest = {}, {"dataset": args.dataset_name, "revision": revision,
                               "seed": args.seed, "splits": {}}
    # 所有记录先校验，再写出，防止标签字段不匹配导致看似成功的残缺数据。
    for target, source in mapping.items():
        split = dataset[source]
        columns = resolve_columns(split.column_names, explicit if all(explicit) else None)
        rows = convert_records(split, columns)
        selected = subset(rows, getattr(args, f"limit_{target}"), args.seed)
        prepared[target] = selected
        manifest["splits"][target] = {"source_split": source, "source_columns": list(columns),
                                        "source_rows": len(rows), "rows": len(selected),
                                        "positive_rows": sum(row.label for row in selected)}
    for target, rows in prepared.items():
        path = args.output_dir / f"{target}.tsv"
        write_tsv(path, rows)
        manifest["splits"][target]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{target}: {len(rows)} -> {path}")
    write_json(args.output_dir / "manifest.json", manifest)


if __name__ == "__main__":
    main()
