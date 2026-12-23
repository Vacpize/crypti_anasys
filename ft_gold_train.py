#!/usr/bin/env python3
"""
Fine-tune on the gold headlines (FINETUNE_PLAN.md, 3.1, 4.1, 5.1): one headline -> probability of a big move
(or of a rise, --target next) of gold until 08:00 UTC of the next trading day. One binary head.
A headline weighs 1 / number of headlines of its day, in training and in the val loss, so every day counts equally.
Early stopping on val loss, the best step is kept; test is predicted once with it.

Run on DGX Spark (from the repo root):
  bash experiments/spark_run.sh ft_gold_train.py --model ProsusAI/finbert --variant M --fold 2022
  ... --max-steps 60 --tag pilot       # short pilot run
Output: experiments/<exp>/<model>/<variant>_<target>_<fold>[_<tag>]/ with config.json, train_log.csv,
metrics.json, daily_val.csv, daily_test.csv, predictions_test.csv; weights stay in checkpoint/ (ignored by git).
"""

import argparse
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from ft_gold_common import (EXP_DIR, FOLDS, TARGETS, load_gold, log_loss_bin, metrics_big, metrics_next, split_of,
                            write_json)
from ft_train import RELEASED, Batches, add_lora, load_classifier, save_checkpoint, short_name


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", choices=["A", "M"], required=True, help="A: headline, M: market block + headline")
    ap.add_argument("--fold", choices=list(FOLDS), required=True)
    ap.add_argument("--target", choices=list(TARGETS), default="big")
    ap.add_argument("--method", choices=["lora", "full"], default="full")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.03, help="share of steps")
    ap.add_argument("--evals-per-epoch", type=int, default=5)
    ap.add_argument("--patience", type=int, default=6, help="evaluations without a better val loss")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    return ap.parse_args()


def find_head(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.Linear) and m.out_features == 1][-1]


def start_from_share(head, share):
    """Bias of the new head = log-odds of the train share: training starts at the constant forecast."""
    if head.bias is None:
        return False
    with torch.no_grad():
        head.weight.mul_(0.1)
        head.bias.fill_(math.log(share / (1 - share)))
    return True


def head_in_float32(head, device):
    """bf16 rounds logits to steps of about 0.01, too coarse for ROC-AUC: the last layer runs in float32."""
    def forward(x):
        with torch.autocast(device, enabled=False):
            return F.linear(x.float(), head.weight.float(), None if head.bias is None else head.bias.float())
    head.forward = forward


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = f"{args.variant}_{args.target}_{args.fold}" + (f"_{args.tag}" if args.tag else "")
    out = os.path.join(EXP_DIR, short_name(args.model), run)
    os.makedirs(out, exist_ok=True)
    print(f"run -> {out}", flush=True)

    news, days = load_gold()
    ycol = TARGETS[args.target]
    days["split"] = split_of(days["day"], args.fold)
    news = news.merge(days[["day", "split", ycol, "r", "event_day", "vol10"]], on="day")
    news = news[(news["split"] != "") & ~((news["split"] == "train") & news["vol10"].isna())].reset_index(drop=True)
    news["w"] = 1.0 / news.groupby("day")["id"].transform("size")
    text = {"A": "text_a", "M": "text_m"}[args.variant]
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    enc = tok(news[text].tolist(), truncation=True, max_length=args.max_len)["input_ids"]
    data = Batches(enc, news[ycol].to_numpy(dtype=np.float32), tok.pad_token_id)
    y_all, w_all = data.labels, news["w"].to_numpy(dtype=np.float32)
    idx = {s: np.where(news["split"] == s)[0] for s in ("train", "val", "test")}
    tr_days = news.iloc[idx["train"]].drop_duplicates("day")
    share = float(tr_days[ycol].mean())
    w_train = torch.from_numpy(w_all / w_all[idx["train"]].mean())
    print("headlines " + ", ".join(f"{s} {len(i):,}" for s, i in idx.items())
          + f"; train share of 1: {share:.3f}; truncated {sum(len(e) >= args.max_len for e in enc)}", flush=True)

    def const_loss(split):
        return log_loss_bin(news.iloc[idx[split]].drop_duplicates("day")[ycol], share)

    dtype = torch.bfloat16 if args.method == "lora" else torch.float32
    model, kind = load_classifier(args.model, 1, dtype)
    if kind == "seq_cls":
        model.config.pad_token_id = tok.pad_token_id
        model.config.get_text_config().pad_token_id = tok.pad_token_id
    biased = start_from_share(find_head(model), share)
    if args.method == "full":                                # with LoRA peft wraps the head and keeps it in float32
        head_in_float32(find_head(model), device)
    if args.method == "lora":
        model = add_lora(model, kind, args)
    model.to(device).train()

    def forward(x, m):
        with torch.autocast(device, dtype=torch.bfloat16):
            return model(input_ids=x.to(device), attention_mask=m.to(device)).logits.float().view(-1)

    @torch.no_grad()
    def predict(rows):
        model.eval()
        p = np.zeros(len(rows))
        order = np.argsort([len(enc[i]) for i in rows])
        for s in range(0, len(order), args.eval_batch):
            o = order[s:s + args.eval_batch]
            x, m, _ = data.make(rows[o])
            p[o] = torch.sigmoid(forward(x, m)).cpu().numpy()
        model.train()
        return p

    def daily(split, p):
        d = news.iloc[idx[split]].assign(p=p)
        g = d.groupby("day").agg(p=("p", "mean"), y=(ycol, "first"), r=("r", "first"),
                                 event_day=("event_day", "first"), n_news=("id", "size"))
        return g.reset_index()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    per_epoch = len(idx["train"]) // args.batch
    total = args.max_steps or int(math.ceil(args.epochs * per_epoch))
    every = max(1, min(total, per_epoch) // args.evals_per_epoch)
    warm = max(1, int(args.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    log, best, best_state, bad, t0 = [], {"val_loss": float("inf"), "step": -1}, None, 0, time.time()

    def run_eval(step, train_loss):
        nonlocal best, best_state, bad
        p = predict(idx["val"])
        yv, wv = y_all[idx["val"]], w_all[idx["val"]]
        q = np.clip(p, 1e-6, 1 - 1e-6)
        vloss = float((-(yv * np.log(q) + (1 - yv) * np.log(1 - q)) * wv).sum() / wv.sum())
        d = daily("val", p)
        row = {"step": step, "epoch": round(step / per_epoch, 3), "train_loss": train_loss, "val_loss": vloss,
               "val_loss_day_mean": log_loss_bin(d["y"], d["p"]),
               "val_auc_day": metrics_big(d)["auc"]}
        log.append(row)
        improved = vloss < best["val_loss"] - 1e-4
        if improved:
            best, bad = dict(row), 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.named_parameters() if v.requires_grad}
        else:
            bad += 1
        print(f"[eval] step {step}/{total} train {train_loss:.4f} val {vloss:.4f} auc {row['val_auc_day']:.3f}"
              + (" *best*" if improved else f" (no gain {bad}/{args.patience})"), flush=True)
        pd.DataFrame(log).to_csv(os.path.join(out, "train_log.csv"), index=False)

    run_eval(0, float("nan"))
    step, num, den = 0, 0.0, 0.0
    rng = np.random.default_rng(args.seed)
    stop = False
    while not stop:
        order = rng.permutation(idx["train"])
        for s in range(0, len(order) - args.batch + 1, args.batch):
            b = order[s:s + args.batch]
            x, m, y = data.make(b)
            w = w_train[b].to(device)
            losses = F.binary_cross_entropy_with_logits(forward(x, m), y.to(device), reduction="none")
            (losses * w).mean().backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            num, den = num + float((losses.detach() * w).sum()), den + float(w.sum())
            if step % every == 0 or step == total:
                run_eval(step, num / den)
                num, den = 0.0, 0.0
                if bad >= args.patience:
                    stop = True
            if step >= total or stop:
                stop = True
                break
    minutes = (time.time() - t0) / 60

    with torch.no_grad():
        named = dict(model.named_parameters())
        for k, v in best_state.items():
            named[k].copy_(v.to(named[k].device))
    if not args.tag:
        save_checkpoint(model, kind, tok, os.path.join(out, "checkpoint"))
    fn = metrics_big if args.target == "big" else metrics_next
    metrics = {}
    for split in ("val", "test"):
        p = predict(idx[split])
        d = daily(split, p)
        d.round(5).to_csv(os.path.join(out, f"daily_{split}.csv"), index=False)
        metrics[split] = fn(d)
        if split == "test":
            news.iloc[idx[split]][["id", "day"]].assign(p=p.round(5)).to_csv(
                os.path.join(out, "predictions_test.csv"), index=False)
    metrics["training"] = {"best": best, "val_loss_const": round(const_loss("val"), 4),
                           "train_loss_const": round(const_loss("train"), 4), "train_share": round(share, 4),
                           "steps_done": step, "steps_planned": total, "minutes": round(minutes, 1)}
    write_json(metrics, os.path.join(out, "metrics.json"))
    write_json({"model": args.model, "released": RELEASED.get(args.model, "unknown"), "head": kind,
                "head_starts_at_train_share": biased, "fold": args.fold, "fold_dates": FOLDS[args.fold],
                "args": vars(args), "headlines": {s: int(len(i)) for s, i in idx.items()},
                "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "torch": torch.__version__},
               os.path.join(out, "config.json"))
    print(f"done in {minutes:.1f} min: best step {best['step']}, val loss {best['val_loss']:.4f} "
          f"(constant {const_loss('val'):.4f}); test {metrics['test']}", flush=True)


if __name__ == "__main__":
    main()
