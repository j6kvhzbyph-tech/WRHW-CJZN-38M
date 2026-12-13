#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""WRHW 第二阶段：SFT 指令微调（把「会接话」变成「会写作文」）。

    python sft.py --data_dir data --pretrain out/pretrain_best.pt --out_dir out

关键点：prompt 部分 labels 置 -100，只在「助手：正文」上算 loss，
否则模型会花大量容量去学习复述用户的问题。
"""
import argparse
import json
import math
import os
import random
import sys
import time

import cpu_env  # 必须在 import torch 之前
import torch
import torch.nn.functional as F

from model import ModelConfig, build_model
from tokenizer import CharVocab, prompt_wrap
import device_utils as du

cpu_env.apply_torch_threads()

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_jsonl(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def encode_example(vocab, prompt, answer, max_len):
    prefix = [vocab.BOS] + vocab.encode(prompt_wrap(prompt))
    answer_ids = vocab.encode(answer) + [vocab.EOS]
    if len(prefix) + len(answer_ids) > max_len:
        keep = max_len - len(prefix)
        if keep < 8:                     # prompt 太长就截断 prompt
            prefix = prefix[: max_len - 8]
            keep = 8
        answer_ids = answer_ids[:keep]
        if answer_ids and answer_ids[-1] != vocab.EOS:
            answer_ids[-1] = vocab.EOS
    ids = prefix + answer_ids
    labels = [-100] * len(prefix) + answer_ids
    return ids, labels


def collate(batch, pad_id):
    max_len = max(len(ids) for ids, _ in batch)
    inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (ids, labels) in enumerate(batch):
        inp[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        lab[i, :len(labels)] = torch.tensor(labels, dtype=torch.long)
    return inp, lab


@torch.no_grad()
def evaluate(model, examples, pad_id, batch_size, device):
    model.eval()
    total_loss, total_tok = 0.0, 0
    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]
        inp, lab = collate(batch, pad_id)
        inp, lab = inp.to(device), lab.to(device)
        # logits[t] 预测的是第 t+1 个 token，所以必须把输入和标签错开一位，
        # 否则模型学成「抄自己」，loss 会掉到 0.000x（假象）
        _, loss = model(inp[:, :-1], lab[:, 1:])
        ntok = int((lab[:, 1:] != -100).sum())
        total_loss += loss.item() * ntok
        total_tok += ntok
    model.train()
    return total_loss / max(1, total_tok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--pretrain", default="out/pretrain_best.pt")
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max_steps", type=int, default=0, help=">0 时覆盖 epochs，便于冒烟测试")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--max_len", type=int, default=1024,
                    help="与预训练 max_seq_len 保持一致；超出部分截断（本语料仅约 3.4%%）")
    ap.add_argument("--eval_interval", type=int, default=50)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--amp_dtype", default="auto", choices=["auto", "bf16", "fp16", "none"])
    ap.add_argument("--no_bf16", action="store_true", help="（旧参数）等价于 --amp_dtype none")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = du.detect_device(args.device)
    du.configure_backends(device)
    if args.no_bf16:
        args.amp_dtype = "none"
    amp_on, amp_dtype = du.pick_amp_dtype(device, args.amp_dtype)
    scaler = None
    if amp_on and du.grad_scaler_needed(amp_dtype):
        try:
            scaler = torch.amp.GradScaler(du.dev_type(device))
        except Exception:  # noqa: BLE001
            amp_on, amp_dtype = False, None
    amp_desc = str(amp_dtype).replace("torch.", "") if amp_on else "fp32"

    vocab = CharVocab.load(os.path.join(args.data_dir, "vocab.json"))
    ck = torch.load(args.pretrain, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = build_model(cfg)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[warn] 载入权重 missing={len(missing)} unexpected={len(unexpected)}")
    model.to(device)

    print("=" * 70)
    print(f"WRHW SFT | 初始权重 val_loss={ck.get('val_loss')} | device={device} "
          f"({du.device_name(device)}) | 精度={amp_desc}")
    print("=" * 70)
    print(f"参数 {model.param_count():,}")

    train_raw = load_jsonl(os.path.join(args.data_dir, "sft_train.jsonl"))
    val_raw = load_jsonl(os.path.join(args.data_dir, "sft_val.jsonl"))
    train_ex = [encode_example(vocab, d["prompt"], d["answer"], args.max_len) for d in train_raw]
    val_ex = [encode_example(vocab, d["prompt"], d["answer"], args.max_len) for d in val_raw]
    print(f"SFT 数据 train={len(train_ex)} val={len(val_ex)} max_len={args.max_len}")

    steps_per_epoch = max(1, len(train_ex) // (args.batch_size * args.grad_accum))
    max_steps = args.max_steps if args.max_steps > 0 else max(1, int(round(steps_per_epoch * args.epochs)))
    warmup = min(args.warmup, max(1, max_steps // 10))
    min_lr = args.lr * args.min_lr_ratio
    print(f"计划 {steps_per_epoch} step/epoch | {max_steps} steps ({args.epochs} epoch)")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        if step >= max_steps:
            return min_lr
        prog = (step - warmup) / max(1, max_steps - warmup)
        return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * prog))

    best_val, bad = float("inf"), 0
    best_path = os.path.join(args.out_dir, "wrhw_sft_best.pt")
    order = list(range(len(train_ex)))
    t0 = time.time()
    step = 0
    model.train()
    try:
        while step < max_steps:
            random.shuffle(order)
            for b in range(0, len(order) - args.batch_size * args.grad_accum + 1,
                           args.batch_size * args.grad_accum):
                if step >= max_steps:
                    break
                lr = lr_at(step)
                for g in optimizer.param_groups:
                    g["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                acc = 0.0
                for k in range(args.grad_accum):
                    s = b + k * args.batch_size
                    batch = [train_ex[order[j]] for j in range(s, s + args.batch_size)]
                    inp, lab = collate(batch, vocab.PAD)
                    inp, lab = inp.to(device), lab.to(device)
                    with du.amp_context(device, amp_on, amp_dtype):
                        _, loss = model(inp[:, :-1], lab[:, 1:])
                    if scaler is not None:
                        scaler.scale(loss / args.grad_accum).backward()
                    else:
                        (loss / args.grad_accum).backward()
                    acc += loss.item() / args.grad_accum
                if scaler is not None:
                    scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                step += 1

                if step % 20 == 0:
                    print(f"  step {step:>5}/{max_steps} | ep {step/steps_per_epoch:5.2f} | "
                          f"lr {lr:.2e} | loss {acc:.4f} | {(time.time()-t0)/60:5.1f}min",
                          flush=True)

                if step % args.eval_interval == 0 or step == max_steps:
                    vl = evaluate(model, val_ex, vocab.PAD, max(4, args.batch_size), device)
                    print(f"  [eval] step {step} | val_loss {vl:.4f} | ppl {math.exp(min(vl,20)):.2f} "
                          f"| best {min(best_val, vl):.4f}", flush=True)
                    if vl < best_val - 1e-4:
                        best_val, bad = vl, 0
                        torch.save({"model": model.state_dict(), "config": ck["config"],
                                    "kind": "sft", "step": step, "val_loss": vl,
                                    "format": "wrhw-v1"}, best_path)
                        print(f"  [save] {best_path} (val_loss={vl:.4f})", flush=True)
                    else:
                        bad += 1
                        if args.patience and bad >= args.patience:
                            print(f"  [early-stop] 连续 {bad} 次未改善")
                            step = max_steps
                            break
    except KeyboardInterrupt:
        print("\n[中断] 保存当前权重 ...")
        torch.save({"model": model.state_dict(), "config": ck["config"], "kind": "sft",
                    "step": step, "val_loss": float("nan"), "format": "wrhw-v1"}, best_path)

    print("=" * 70)
    print(f"SFT 完成 | 用时 {(time.time()-t0)/60:.1f} min | 最佳 val_loss={best_val:.4f}")
    print(f"模型: {best_path}")
    print("下一步: python sample.py --ckpt out/wrhw_sft_best.pt --chat")


if __name__ == "__main__":
    main()
