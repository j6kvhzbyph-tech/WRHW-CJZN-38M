#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""WRHW 推理 / 写作。

交互模式（推荐）：
    python sample.py --ckpt out/wrhw_sft_best.pt --chat

单次生成：
    python sample.py --ckpt out/wrhw_sft_best.pt --title "我的妈妈" --grade 5 --words 500
    python sample.py --ckpt out/wrhw_sft_best.pt --prompt "写一篇关于秋天的作文"

原始续写（适合预训练权重）：
    python sample.py --ckpt out/pretrain_best.pt --raw --prompt "秋天到了，"
"""
import argparse
import os
import sys

import torch

from model import ModelConfig, build_model
from tokenizer import CharVocab, prompt_wrap
import device_utils as du

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = build_model(cfg)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, cfg, ck


def build_prompt(args):
    if args.raw:
        return args.prompt or ""
    if args.title:
        grade = args.grade or 5
        words = args.words or 500
        return f"请以《{args.title}》为题，写一篇{grade}年级水平的作文，约{words}字。"
    return args.prompt or "请写一篇作文。"


def generate(model, vocab, prompt, args, device):
    if args.raw:
        ids = [vocab.BOS] + vocab.encode(prompt)
    else:
        ids = [vocab.BOS] + vocab.encode(prompt_wrap(prompt))
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        eos_id=vocab.EOS,
        max_ctx=args.max_ctx,
    )
    new_ids = out[0, len(ids):].tolist()
    return vocab.decode(new_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/wrhw_sft_best.pt")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--title", default=None, help="作文题，如「我的妈妈」")
    ap.add_argument("--grade", type=int, default=None)
    ap.add_argument("--words", type=int, default=None)
    ap.add_argument("--raw", action="store_true", help="原始续写，不加对话前缀")
    ap.add_argument("--chat", action="store_true", help="交互模式")
    ap.add_argument("--max_new_tokens", type=int, default=1200)
    ap.add_argument("--max_ctx", type=int, default=0, help="0=等于训练时的 max_seq_len")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--repetition_penalty", type=float, default=1.08)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = du.detect_device(args.device)

    vocab = CharVocab.load(os.path.join(args.data_dir, "vocab.json"))
    model, cfg, ck = load_model(args.ckpt, device)
    args.max_ctx = args.max_ctx or cfg.max_seq_len

    kind = ck.get("kind", "pretrain")
    print(f"WRHW | {args.ckpt} | {model.param_count():,} 参数 | {kind} | "
          f"val_loss={ck.get('val_loss')} | device={device}")
    if kind != "sft" and not args.raw:
        print("[提示] 这是预训练权重，对话效果会很差；建议加 --raw 或先跑 sft.py\n")

    def run(prompt):
        text = generate(model, vocab, prompt, args, device)
        print("-" * 70)
        print(text)
        print("-" * 70)
        clean = [c for c in text if c.strip()]
        print(f"[{len(clean)} 字]")
        return text

    if args.chat:
        print("进入交互模式。输入作文要求（如「以《春天》为题写一篇五年级作文」），空行退出。\n")
        while True:
            try:
                q = input("你 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q:
                break
            run(q)
            print()
    else:
        run(build_prompt(args))


if __name__ == "__main__":
    main()
