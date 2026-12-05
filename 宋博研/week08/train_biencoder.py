"""
BiEncoder（表示型）训练：LCQMC + hfl/rbt6 + CosineEmbeddingLoss。

  # 冒烟测试（1/1000 数据，几分钟）
  python train_biencoder.py --fraction 0.001 --epochs 1 --tag smoke

  # 正式训练（默认配置，本机 CPU 约 3.5~4 小时，见 README）
  python train_biencoder.py

流程：train 上训练 → 每个 epoch 在 validation 上搜阈值并按 F1(w) 选最优
     → 训练结束用最优 checkpoint + 验证集阈值，在 test 上评估一次（test 有标签，不参与任何选择）。
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup

from hw.common import (MODEL_DIR, OUT_DIR, BiCollate, Budget, PairRows, binary_metrics, check_prepared,
                       fmt_s, load_splits, param_groups, pick_device, quiet_transformers, safe_auc,
                       save_json, search_threshold, set_seed, to_device)
from hw.models import BiEncoder, count_params


@torch.no_grad()
def predict_sims(model, loader, device):
    model.eval()
    sims, labels = [], []
    for batch in loader:
        ua, ub = model(to_device(batch["a"], device), to_device(batch["b"], device))
        sims.extend(F.cosine_similarity(ua, ub, dim=-1).cpu().tolist())
        labels.extend(batch["label"].tolist())
    return np.array(sims), np.array(labels)


def evaluate(model, loader, device, threshold=None):
    """threshold=None：在这份数据上搜阈值（只对 validation 这么做）；否则用给定阈值。"""
    sims, labels = predict_sims(model, loader, device)
    if threshold is None:
        threshold = search_threshold(sims, labels)
    m = binary_metrics(labels, (sims >= threshold).astype(int))
    m.update(threshold=float(threshold), auc=safe_auc(labels, sims),
             sim_mean_pos=float(sims[labels == 1].mean()) if (labels == 1).any() else float("nan"),
             sim_mean_neg=float(sims[labels == 0].mean()) if (labels == 0).any() else float("nan"))
    return m


def main():
    args = parse_args()
    check_prepared()
    quiet_transformers()
    set_seed(args.seed)
    device = pick_device(args.device)
    tag = f"_{args.tag}" if args.tag else ""
    ckpt_path = OUT_DIR / "checkpoints" / f"biencoder{tag}.pt"
    log_path = OUT_DIR / "logs" / f"biencoder{tag}.json"
    print(f"设备: {device}  基座: {MODEL_DIR.name}  数据: LCQMC")

    train_rows, val_rows, test_rows = load_splits(args)
    tok = BertTokenizerFast.from_pretrained(str(MODEL_DIR))
    collate = BiCollate(tok, args.max_length)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(PairRows(train_rows), batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, generator=g)
    val_loader = DataLoader(PairRows(val_rows), batch_size=args.eval_batch_size, collate_fn=collate)
    test_loader = DataLoader(PairRows(test_rows), batch_size=args.eval_batch_size, collate_fn=collate)

    model = BiEncoder(MODEL_DIR).to(device)
    print(f"可训练参数: {count_params(model) / 1e6:.1f}M")
    optimizer = torch.optim.AdamW(param_groups(model.named_parameters(), args.lr))
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    print(f"每 epoch {len(train_loader)} 步，共 {total_steps} 步")

    budget = Budget(args.time_budget_h)
    history, best_f1, stopped_early = [], -1.0, False
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss, seen = time.time(), 0.0, 0
        for step, batch in enumerate(train_loader, 1):
            ua, ub = model(to_device(batch["a"], device), to_device(batch["b"], device))
            target = batch["label"].to(device).float() * 2 - 1            # 0/1 → -1/+1
            loss = F.cosine_embedding_loss(ua, ub, target, margin=args.margin)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            run_loss += loss.item() * target.size(0)
            seen += target.size(0)
            if step % args.log_every == 0 or step == len(train_loader):
                speed = (time.time() - t0) / step
                eta = speed * (len(train_loader) - step)
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {run_loss / seen:.4f} "
                      f"{speed:.2f}s/step 本轮剩余约 {fmt_s(eta)}", flush=True)
            if budget.exceeded():
                print(f"  ⚠ 超过时间预算 {args.time_budget_h}h，提前结束训练")
                stopped_early = True
                break

        val = evaluate(model, val_loader, device)
        rec = {"epoch": epoch, "train_loss": run_loss / max(seen, 1), "epoch_time_s": round(time.time() - t0, 1),
               **{f"val_{k}": v for k, v in val.items()}}
        history.append(rec)
        print(f"Epoch {epoch} | loss {rec['train_loss']:.4f} | val acc {val['accuracy']:.4f} "
              f"F1(w) {val['f1_weighted']:.4f} F1(正例) {val['f1_pos']:.4f} 阈值 {val['threshold']:.2f} "
              f"AUC {val['auc']:.4f} | {fmt_s(rec['epoch_time_s'])}")
        if val["f1_weighted"] > best_f1:
            best_f1 = val["f1_weighted"]
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "threshold": val["threshold"],
                        "epoch": epoch, "args": vars(args)}, ckpt_path)
            print(f"  ✓ 保存最优 → {ckpt_path.relative_to(OUT_DIR.parent)}")
        if stopped_early:
            break

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test = evaluate(model, test_loader, device, threshold=ckpt["threshold"])
    print(f"\n[test] 用 epoch {ckpt['epoch']} 的模型 + 验证集阈值 {ckpt['threshold']:.2f}："
          f"acc {test['accuracy']:.4f} F1(w) {test['f1_weighted']:.4f} F1(正例) {test['f1_pos']:.4f} "
          f"P {test['precision_pos']:.4f} R {test['recall_pos']:.4f} AUC {test['auc']:.4f}")
    save_json({"method": "biencoder", "device": str(device), "args": vars(args), "history": history,
               "best_epoch": ckpt["epoch"], "threshold": ckpt["threshold"], "test": test,
               "stopped_early": stopped_early, "total_time_s": round(budget.elapsed(), 1)}, log_path)
    print(f"总耗时 {fmt_s(budget.elapsed())}，日志 → {log_path.relative_to(OUT_DIR.parent)}")


def parse_args():
    p = argparse.ArgumentParser(description="BiEncoder on LCQMC (hfl/rbt6)")
    p.add_argument("--train_size", type=int, default=60000, help="训练集采样条数，0=全量 238,766")
    p.add_argument("--fraction", type=float, default=None, help="所有 split 都只取这个比例（冒烟测试用 0.001）")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--max_length", type=int, default=32, help="单句最大 token 数（LCQMC 单句 p99 约 28 字）")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--time_budget_h", type=float, default=4.5, help="训练时间上限（小时），0=不限")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--device", default="auto", help="auto / mps / cuda / cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="")
    return p.parse_args()


if __name__ == "__main__":
    main()
