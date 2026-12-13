#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""WRHW 生成质量评测：不只看 loss，看它实际写出来的东西。

    python eval.py --ckpt out/wrhw_sft_best.pt --n 3

指标说明（都是低成本、可自查的硬指标）：
  distinct-1/2/3  不重复 n-gram 占比，越低越说明在复读
  max_10gram      出现次数最多的 10-gram 重复了几次，>3 基本就是车轱辘话
  汉字占比        低于 0.8 说明混进了乱码/符号
  标点密度        每 100 字的逗号句号数，过密或过疏都不像人写的
  <eos> 命中率    能否自己收尾（而不是被 max_new_tokens 截断）
"""
import argparse
import json
import os
import statistics
import sys

import torch

from model import ModelConfig, build_model
from tokenizer import CharVocab, prompt_wrap
import device_utils as du

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROMPTS = [
    ("我的妈妈", 3, 300),
    ("秋天的校园", 4, 400),
    ("我的心爱之物", 5, 500),
    ("这儿真美", 3, 350),
    ("那一刻，我长大了", 5, 550),
    ("难忘的一件事", 4, 450),
    ("春天来了", 2, 200),
    ("我的好朋友", 3, 320),
    ("学写游记", 8, 700),
    ("生活因____而精彩", 7, 650),
    ("我的植物朋友", 3, 380),
    ("总有一种力量让我泪流满面", 9, 800),
]


def ngrams(text, n):
    return [text[i:i + n] for i in range(max(0, len(text) - n + 1))]


def distinct_n(text, n):
    g = ngrams(text, n)
    return len(set(g)) / len(g) if g else 0.0


def max_ngram_repeat(text, n=10):
    from collections import Counter

    g = ngrams(text, n)
    if not g:
        return 0
    return Counter(g).most_common(1)[0][1]


def metrics(text):
    chars = [c for c in text if not c.isspace()]
    han = sum(1 for c in chars if "\u4e00" <= c <= "\u9fff")
    punct = sum(1 for c in chars if c in "，。！？；：、“”‘’（）《》")
    return {
        "chars": len(chars),
        "distinct1": round(distinct_n(text, 1), 4),
        "distinct2": round(distinct_n(text, 2), 4),
        "distinct3": round(distinct_n(text, 3), 4),
        "max_10gram": max_ngram_repeat(text, 10),
        "han_ratio": round(han / len(chars), 3) if chars else 0.0,
        "punct_per_100": round(punct / len(chars) * 100, 1) if chars else 0.0,
    }


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/wrhw_sft_best.pt")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n", type=int, default=3, help="每个题目生成几篇")
    ap.add_argument("--max_new_tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--repetition_penalty", type=float, default=1.08)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="eval_report.json")
    ap.add_argument("--save_text", default="eval_samples.txt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = du.detect_device(args.device)

    vocab = CharVocab.load(os.path.join(args.data_dir, "vocab.json"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = build_model(cfg)
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()})
    model.to(device).eval()

    print("=" * 78)
    print(f"WRHW 评测 | {args.ckpt} | {model.param_count():,} 参数 | "
          f"kind={ck.get('kind','pretrain')} | val_loss={ck.get('val_loss')}")
    print("=" * 78)

    records, texts = [], []
    for title, grade, words in PROMPTS:
        for k in range(args.n):
            prompt = f"请以《{title}》为题，写一篇{grade}年级水平的作文，约{words}字。"
            ids = [vocab.BOS] + vocab.encode(prompt_wrap(prompt))
            idx = torch.tensor([ids], dtype=torch.long, device=device)
            out = model.generate(idx, max_new_tokens=args.max_new_tokens,
                                 temperature=args.temperature, top_k=args.top_k,
                                 top_p=args.top_p, repetition_penalty=args.repetition_penalty,
                                 eos_id=vocab.EOS, max_ctx=cfg.max_seq_len)
            new_ids = out[0, len(ids):].tolist()
            finished = bool(new_ids) and int(new_ids[-1]) == vocab.EOS
            text = vocab.decode(new_ids)
            m = metrics(text)
            m.update({"title": title, "grade": grade, "target_words": words,
                      "sample": k, "finished": finished})
            records.append(m)
            texts.append(f"{'='*78}\n[{title} / {grade}年级 / 目标{words}字 / #{k+1}]\n"
                         f"{'-'*78}\n{text}\n")

    # ---- 汇总 ----
    def agg(key):
        vals = [r[key] for r in records]
        return f"{statistics.mean(vals):8.2f}"

    def row(label, group):
        n = len(group)
        return (f"{label:<24}{group[0]['target_words']:>6}"
                f"{statistics.mean(g['chars'] for g in group):>7.0f}"
                f"{statistics.mean(g['distinct1'] for g in group):>8.3f}"
                f"{statistics.mean(g['distinct2'] for g in group):>8.3f}"
                f"{statistics.mean(g['distinct3'] for g in group):>8.3f}"
                f"{max(g['max_10gram'] for g in group):>7}"
                f"{statistics.mean(g['han_ratio'] for g in group):>7.3f}"
                f"{statistics.mean(g['punct_per_100'] for g in group):>8.1f}"
                f"{('%d/%d' % (sum(g['finished'] for g in group), n)):>8}")

    print(f"{'题目':<24}{'目标':>6}{'实际':>7}{'D-1':>8}{'D-2':>8}{'D-3':>8}"
          f"{'max10':>7}{'汉字':>7}{'标点':>8}{'收尾':>8}")
    print("-" * 84)
    prev, group = None, []
    for r in records + [{"title": None}]:
        if r["title"] != prev:
            if group:
                print(row(prev, group))
            prev, group = r["title"], ([] if r["title"] is None else [r])
        else:
            group.append(r)

    print("-" * 84)
    print(f"总体  平均字数={agg('chars')}  D-2={agg('distinct2')}  "
          f"汉字占比={agg('han_ratio')}  收尾率="
          f"{sum(r['finished'] for r in records)}/{len(records)}")
    worst = max(records, key=lambda r: r["max_10gram"])
    print(f"最差重复：{worst['title']} #{worst['sample']+1} 的 10-gram 重复了 "
          f"{worst['max_10gram']} 次")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    with open(args.save_text, "w", encoding="utf-8") as f:
        f.write("\n".join(texts))
    print(f"\n明细: {args.out}\n原文: {args.save_text}")


if __name__ == "__main__":
    main()
