"""
CrossEncoder（交互型）训练：LCQMC + hfl/rbt6 + CrossEntropyLoss。

  # 冒烟测试（1/1000 数据，几分钟）
  python train_crossencoder.py --fraction 0.001 --epochs 1 --tag smoke

  # 正式训练（默认配置，本机 CPU 约 3.5~4 小时，见 README）
  python train_crossencoder.py

流程：train 上训练 → 每个 epoch 在 validation 上按 F1(w) 选最优（argmax，无阈值）
     → 训练结束用最优 checkpoint 在 test 上评估一次。
"""

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup

from hw.common import (MODEL_DIR, OUT_DIR, Budget, CrossCollate, PairRows, binary_metrics, check_prepared,
                       fmt_s, load_splits, param_groups, pick_device, quiet_transformers, safe_auc,
                       save_json, set_seed, to_device)
from hw.models import CrossEncoder, count_params


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        logits = model(**to_device(batch["enc"], device))
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())   # “相似”的概率
        labels.extend(batch["label"].tolist())
    probs, labels = np.array(probs), np.array(labels)
    m = binary_metrics(labels, (probs >= 0.5).astype(int))                  # 二分类 argmax ⇔ 概率 ≥ 0.5
    m["auc"] = safe_auc(labels, probs)
    return m


def main():
    args = parse_args()
    check_prepared()
    quiet_transformers()
    set_seed(args.seed)
    device = pick_device(args.device)
    tag = f"_{args.tag}" if args.tag else ""
    ckpt_path = OUT_DIR / "checkpoints" / f"crossencoder{tag}.pt"
    log_path = OUT_DIR / "logs" / f"crossencoder{tag}.json"
    print(f"设备: {device}  基座: {MODEL_DIR.name}  数据: LCQMC")

    train_rows, val_rows, test_rows = load_splits(args)
    tok = BertTokenizerFast.from_pretrained(str(MODEL_DIR))
    collate = CrossCollate(tok, args.max_length)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(PairRows(train_rows), batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, generator=g)
    val_loader = DataLoader(PairRows(val_rows), batch_size=args.eval_batch_size, collate_fn=collate)
    test_loader = DataLoader(PairRows(test_rows), batch_size=args.eval_batch_size, collate_fn=collate)

    model = CrossEncoder(MODEL_DIR).to(device)
    print(f"可训练参数: {count_params(model) / 1e6:.1f}M")
    head = {id(p) for p in model.classifier.parameters()}
    bert_named = [(n, p) for n, p in model.named_parameters() if id(p) not in head]
    optimizer = torch.optim.AdamW(
        param_groups(bert_named, args.lr)
        + [{"params": list(model.classifier.parameters()), "lr": args.lr * args.head_lr_mult, "weight_decay": 0.01}])
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    criterion = nn.CrossEntropyLoss()
    print(f"每 epoch {len(train_loader)} 步，共 {total_steps} 步")

    budget = Budget(args.time_budget_h)
    history, best_f1, stopped_early = [], -1.0, False
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss, correct, seen = time.time(), 0.0, 0, 0
        for step, batch in enumerate(train_loader, 1):
            labels = batch["label"].to(device)
            logits = model(**to_device(batch["enc"], device))
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            run_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(-1) == labels).sum().item()
            seen += labels.size(0)
            if step % args.log_every == 0 or step == len(train_loader):
                speed = (time.time() - t0) / step
                eta = speed * (len(train_loader) - step)
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {run_loss / seen:.4f} "
                      f"acc {correct / seen:.4f} {speed:.2f}s/step 本轮剩余约 {fmt_s(eta)}", flush=True)
            if budget.exceeded():
                print(f"  ⚠ 超过时间预算 {args.time_budget_h}h，提前结束训练")
                stopped_early = True
                break

        val = evaluate(model, val_loader, device)
        rec = {"epoch": epoch, "train_loss": run_loss / max(seen, 1), "train_acc": correct / max(seen, 1),
               "epoch_time_s": round(time.time() - t0, 1), **{f"val_{k}": v for k, v in val.items()}}
        history.append(rec)
        print(f"Epoch {epoch} | loss {rec['train_loss']:.4f} | val acc {val['accuracy']:.4f} "
              f"F1(w) {val['f1_weighted']:.4f} F1(正例) {val['f1_pos']:.4f} AUC {val['auc']:.4f} "
              f"| {fmt_s(rec['epoch_time_s'])}")
        if val["f1_weighted"] > best_f1:
            best_f1 = val["f1_weighted"]
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "args": vars(args)}, ckpt_path)
            print(f"  ✓ 保存最优 → {ckpt_path.relative_to(OUT_DIR.parent)}")
        if stopped_early:
            break

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test = evaluate(model, test_loader, device)
    print(f"\n[test] 用 epoch {ckpt['epoch']} 的模型："
          f"acc {test['accuracy']:.4f} F1(w) {test['f1_weighted']:.4f} F1(正例) {test['f1_pos']:.4f} "
          f"P {test['precision_pos']:.4f} R {test['recall_pos']:.4f} AUC {test['auc']:.4f}")
    save_json({"method": "crossencoder", "device": str(device), "args": vars(args), "history": history,
               "best_epoch": ckpt["epoch"], "test": test, "stopped_early": stopped_early,
               "total_time_s": round(budget.elapsed(), 1)}, log_path)
    print(f"总耗时 {fmt_s(budget.elapsed())}，日志 → {log_path.relative_to(OUT_DIR.parent)}")


def parse_args():
    p = argparse.ArgumentParser(description="CrossEncoder on LCQMC (hfl/rbt6)")
    p.add_argument("--train_size", type=int, default=60000, help="训练集采样条数，0=全量 238,766")
    p.add_argument("--fraction", type=float, default=None, help="所有 split 都只取这个比例（冒烟测试用 0.001）")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--max_length", type=int, default=64, help="两句拼接后的最大 token 数（LCQMC 句对 p99 约 60 字）")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr_mult", type=float, default=5.0, help="分类头学习率倍数")
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--time_budget_h", type=float, default=4.5, help="训练时间上限（小时），0=不限")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--device", default="auto", help="auto / mps / cuda / cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="")
    return p.parse_args()


if __name__ == "__main__":
    main()
