"""用一致的数据和参数运行两个模型，将真实评估结果汇总为 CSV。"""

import argparse
import csv

from common import ROOT, require_empty_directory, run_training, training_parser

CSV_COLUMNS = ("model", "base_model", "device", "seed", "max_length", "batch_size",
               "train_examples", "validation_examples", "num_examples", "trained_steps",
               "best_epoch", "best_step", "threshold", "accuracy", "precision", "recall", "f1",
               "loss", "tp", "fp", "tn", "fn", "fit_seconds", "eval_seconds", "pairs_per_second",
               "train_sha256", "validation_sha256", "test_sha256", "checkpoint", "data_dir")


def write_comparison(path, results):
    if len(results) != 2 or {row["model"] for row in results} != {"biencoder", "crossencoder"}:
        raise ValueError("必须同时提供两种模型的真实结果")
    for key in ("train_sha256", "validation_sha256", "test_sha256", "seed", "max_length", "batch_size", "base_model"):
        if results[0][key] != results[1][key]:
            raise ValueError(f"比较条件不一致：{key}")
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = training_parser("comparison")
    parser.set_defaults(output_dir=ROOT / "runs" / "comparison")
    args = parser.parse_args()
    if not args.eval_only:
        require_empty_directory(args.output_dir)
    csv_path = args.output_dir / ("comparison_eval.csv" if args.eval_only else "comparison.csv")
    if csv_path.exists():
        raise FileExistsError(f"拒绝覆盖结果：{csv_path}")
    results = []
    for kind in ("biencoder", "crossencoder"):
        model_args = argparse.Namespace(**vars(args))
        model_args.output_dir = args.output_dir / kind
        results.append(run_training(kind, model_args))
    write_comparison(csv_path, results)
    print(f"比较结果已保存：{csv_path.resolve()}")


if __name__ == "__main__":
    main()
