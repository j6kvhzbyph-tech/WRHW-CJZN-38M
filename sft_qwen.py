#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""WRHW-0.5B：在 Qwen3-0.6B 上做 LoRA 微调（自实现 LoRA，不依赖 peft）。

为什么不用 peft：
    peft 0.22 的 get_peft_model 在 Intel XPU 上会直接段错误（0xC0000005 访问冲突），
    实测必现。自己实现 LoRALinear 只需 40 行，完全可控，也便于存/加载与合并。

为什么是微调而不是从零训练：
    0.5B 从零需要 100 亿 token 语料 + 8.2 GB 显存（仅参数状态），A380 只有 5.8 GB。
    Qwen3-0.6B 自带 36T token 的中文底子，我们只把它「改成作文文体」。

XPU 实测内存（T=512, bs=1）：
    权重 bf16 1.11 GB | 前向 +0.15 GB | 训练峰值约 2.6 GB（含梯度与激活）

用法：
    python sft_qwen.py --data_dir data --out_dir out_qwen --max_steps 300
    python sft_qwen.py --chat --adapter out_qwen/lora.pt
"""
import argparse
import json
import math
import os
import random
import sys
import time

import cpu_env  # 必须在 torch 之前

import torch
import torch.nn as nn
import torch.nn.functional as F

import device_utils as du

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SYSTEM_PROMPT = ("你是一位擅长写作的中文老师，能根据题目、年级和字数要求，"
                 "写出结构完整、语言通顺、符合学生水平的作文。")

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj")


# --------------------------------------------------------------------------- #
# 自实现 LoRA
# --------------------------------------------------------------------------- #
class LoRALinear(nn.Module):
    """y = Wx + (alpha/r) * B(A(dropout(x)))

    低秩矩阵用 float32 存放：只有 1.7% 参数，多花 40 MB 换来更稳的训练。
    """

    def __init__(self, base: nn.Linear, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        x32 = self.drop(x).float()
        y = (x32 @ self.lora_A.t()) @ self.lora_B.t()
        return out + (y * self.scaling).to(out.dtype)


def inject_lora(model, r=16, alpha=32, dropout=0.05):
    """把匹配 TARGET_SUFFIXES 的 nn.Linear 换成 LoRALinear，返回替换数量。"""
    n = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear) or isinstance(mod, LoRALinear):
            continue
        if not name.endswith(TARGET_SUFFIXES):
            continue
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, LoRALinear(mod, r, alpha, dropout))
        n += 1
    return n


def lora_params(model):
    out = []
    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            p.requires_grad = True
            out.append(p)
        else:
            p.requires_grad = False
    return out


def save_lora(model, path, cfg):
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
          if "lora_A" in k or "lora_B" in k}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"lora": sd, "cfg": cfg}, path)


def load_lora(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    n = inject_lora(model, r=cfg.get("r", 16), alpha=cfg.get("alpha", 32),
                    dropout=0.0)
    missing, unexpected = model.load_state_dict(ck["lora"], strict=False)
    lora_params(model)
    return n, len(ck["lora"]), cfg


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def build_prompt_ids(tok, user, system=SYSTEM_PROMPT):
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": user}]
    try:
        return list(tok.apply_chat_template(msgs, tokenize=True,
                                            add_generation_prompt=True,
                                            return_dict=False))
    except Exception:  # noqa: BLE001
        text = (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
        return tok(text, add_special_tokens=False)["input_ids"]


def encode_example(tok, prompt, answer, max_len):
    p_ids = build_prompt_ids(tok, prompt)
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    if eos is None or eos == tok.unk_token_id:
        eos = tok.eos_token_id
    a_ids = a_ids + [eos]
    if len(p_ids) + len(a_ids) > max_len:
        keep = max_len - len(p_ids)
        if keep < 16:
            p_ids = p_ids[: max_len - 16]
            keep = 16
        a_ids = a_ids[:keep]
        a_ids[-1] = eos
    return p_ids + a_ids, [-100] * len(p_ids) + a_ids


def collate(batch, pad_id):
    L = max(len(x) for x, _ in batch)
    inp = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (ids, labels) in enumerate(batch):
        inp[i, :len(ids)] = torch.tensor(ids)
        lab[i, :len(labels)] = torch.tensor(labels)
        att[i, :len(ids)] = 1
    return inp, lab, att


def masked_ce(logits, targets, chunk=192):
    """分块交叉熵：Qwen 词表 151936，整块 float32 化会吃 400+ MB。"""
    V = logits.size(-1)
    total, nt = None, 0
    for i in range(0, targets.size(1), chunk):
        lg = logits[:, i:i + chunk, :].float().reshape(-1, V)
        t = targets[:, i:i + chunk].reshape(-1)
        k = int((t != -100).sum())
        if k == 0:
            continue
        loss = F.cross_entropy(lg, t, ignore_index=-100, reduction="sum")
        total = loss if total is None else total + loss
        nt += k
    if total is None:
        return logits.sum() * 0.0
    return total / max(nt, 1)


def load_jsonl(path, limit=0):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


@torch.no_grad()
def evaluate(model, examples, pad_id, device, amp_dtype):
    model.eval()
    total, ntok = 0.0, 0
    for ids, labels in examples:
        inp, lab, att = collate([(ids, labels)], pad_id)
        inp, lab, att = inp.to(device), lab.to(device), att.to(device)
        with du.amp_context(device, amp_dtype is not None, amp_dtype):
            out = model(input_ids=inp, attention_mask=att)
        loss = masked_ce(out.logits[:, :-1, :], lab[:, 1:])
        k = int((lab[:, 1:] != -100).sum())
        total += loss.item() * max(k, 1)
        ntok += max(k, 1)
    model.train()
    return total / max(1, ntok)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models/Qwen3-0.6B")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="out_qwen")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--eval_interval", type=int, default=50)
    ap.add_argument("--loss_chunk", type=int, default=64,
                    help="交叉熵分块大小；XPU 上大块 float32 会分配失败")
    ap.add_argument("--loss_on_cpu", action="store_true",
                    help="把 logits 搬到 CPU 算 loss（XPU 分配器对大块 float32 有 bug）")
    ap.add_argument("--eval_samples", type=int, default=32)
    ap.add_argument("--no_grad_checkpoint", dest="grad_checkpoint", action="store_false")
    ap.add_argument("--grad_checkpoint", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=800)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.device = du.detect_device(args.device)
    du.configure_backends(args.device)
    amp_on, amp_dtype = du.pick_amp_dtype(args.device, "auto")
    args.amp_dtype = amp_dtype if amp_on else None

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is None or im_end == tok.unk_token_id:
        im_end = tok.eos_token_id

    print("=" * 72)
    print(f"WRHW-0.5B | {args.model_dir} | device={args.device} "
          f"({du.device_name(args.device)}) | 精度={str(amp_dtype).replace('torch.', '')}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True)
    model.config.use_cache = False

    # ---------------- 推理 ----------------
    if args.chat or args.prompt:
        adapter = args.adapter or os.path.join(args.out_dir, "lora.pt")
        n_rep = 0
        if os.path.exists(adapter):
            n_rep, n_t, cfg = load_lora(model, adapter)
            print(f"[adapter] {adapter} | 注入 {n_rep} 层 | r={cfg.get('r')}")
        else:
            print(f"[warn] 未找到 {adapter}，使用基座模型")
        model.to(args.device).eval()
        eos_ids = [im_end, tok.eos_token_id]
        gen_kw = dict(max_new_tokens=args.max_new_tokens, do_sample=True,
                      temperature=args.temperature, top_p=0.9, top_k=40,
                      repetition_penalty=args.repetition_penalty,
                      eos_token_id=eos_ids,
                      pad_token_id=tok.pad_token_id)

        def run(q):
            ids = build_prompt_ids(tok, q)
            inp = torch.tensor([ids], dtype=torch.long, device=args.device)
            with torch.no_grad(), du.amp_context(args.device, args.amp_dtype is not None,
                                                 args.amp_dtype):
                out = model.generate(inp, **gen_kw)
            txt = tok.decode(out[0, len(ids):], skip_special_tokens=True).strip()
            print("-" * 72)
            print(txt)
            print("-" * 72, f"\n[{len(txt)} 字]\n")

        if args.chat:
            print("进入作文交互模式（空行退出）。例：以《我的妈妈》为题写一篇五年级作文，约 500 字\n")
            while True:
                try:
                    q = input("你 > ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not q:
                    break
                run(q)
        else:
            run(args.prompt)
        return 0

    # ---------------- 训练 ----------------
    # 注意顺序：必须先在 CPU 上注入 LoRA，再整体搬到设备，
    # 否则新创建的 lora_A/lora_B 会留在 CPU 上导致 matmul 设备不匹配。
    n_rep = inject_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    model.to(args.device)
    params = lora_params(model)
    n_train = sum(p.numel() for p in params)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"LoRA 注入 {n_rep} 层 | 可训练 {n_train/1e6:.2f} M / 总 {n_all/1e6:.1f} M "
          f"({n_train/n_all*100:.2f}%) | r={args.lora_r} alpha={args.lora_alpha}")

    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        print(f"梯度检查点: {getattr(model, 'is_gradient_checkpointing', '?')}")

    train_raw = load_jsonl(os.path.join(args.data_dir, "sft_train.jsonl"), args.max_samples)
    val_raw = load_jsonl(os.path.join(args.data_dir, "sft_val.jsonl"), args.eval_samples)
    t_pre = time.time()
    train_ex = [encode_example(tok, d["prompt"], d["answer"], args.max_len) for d in train_raw]
    val_ex = [encode_example(tok, d["prompt"], d["answer"], args.max_len) for d in val_raw]
    tps = [len(x) for x, _ in train_ex]
    print(f"数据 train={len(train_ex)} val={len(val_ex)} | 序列长均值 {sum(tps)/len(tps):.0f} "
          f"| 预处理 {time.time()-t_pre:.1f}s")
    print(f"每 epoch 约 {sum(tps)/1e6:.2f} M token")

    spl = max(1, len(train_ex) // (args.batch_size * args.grad_accum))
    max_steps = args.max_steps or max(1, int(round(spl * args.epochs)))
    print(f"计划 {spl} step/epoch | {max_steps} steps "
          f"({max_steps*args.batch_size*args.grad_accum/len(train_ex):.2f} epoch)")

    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                            weight_decay=0.0)
    min_lr = args.lr * 0.1
    warmup = min(args.warmup, max(1, max_steps // 10))

    def lr_at(s):
        if s < warmup:
            return args.lr * (s + 1) / warmup
        if s >= max_steps:
            return min_lr
        p = (s - warmup) / max(1, max_steps - warmup)
        return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * p))

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_cfg = {"r": args.lora_r, "alpha": args.lora_alpha,
                "targets": list(TARGET_SUFFIXES), "max_len": args.max_len}
    best_val, step = float("inf"), 0
    order = list(range(len(train_ex)))
    t0 = time.time()
    model.train()
    try:
        while step < max_steps:
            random.shuffle(order)
            span = args.batch_size * args.grad_accum
            for s in range(0, len(order) - span + 1, span):
                if step >= max_steps:
                    break
                lr = lr_at(step)
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.zero_grad(set_to_none=True)
                acc = 0.0
                for k in range(args.grad_accum):
                    b = s + k * args.batch_size
                    batch = [train_ex[order[j]] for j in range(b, b + args.batch_size)]
                    inp, lab, att = collate(batch, tok.pad_token_id)
                    inp, lab, att = (inp.to(args.device), lab.to(args.device),
                                     att.to(args.device))
                    with du.amp_context(args.device, args.amp_dtype is not None,
                                        args.amp_dtype):
                        out = model(input_ids=inp, attention_mask=att)
                    if args.loss_on_cpu:
                        lg = out.logits[:, :-1, :].cpu()
                        t = lab[:, 1:].cpu()
                    else:
                        lg, t = out.logits[:, :-1, :], lab[:, 1:]
                    loss = masked_ce(lg, t, chunk=args.loss_chunk) / args.grad_accum
                    del out, lg, t
                    loss.backward()
                    acc += loss.item()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                step += 1

                if step % 10 == 0:
                    el = time.time() - t0
                    tokps = step * span * (sum(tps) / len(tps)) / el
                    print(f"  step {step:>5}/{max_steps} | lr {lr:.2e} | loss {acc:.4f} | "
                          f"{el/60:5.1f}min | {tokps/1e3:5.1f}k tok/s", flush=True)
                if step % args.eval_interval == 0 or step == max_steps:
                    vl = evaluate(model, val_ex, tok.pad_token_id, args.device, args.amp_dtype)
                    print(f"  [eval] step {step} | val_loss {vl:.4f} | "
                          f"ppl {math.exp(min(vl, 20)):.2f}", flush=True)
                    if vl < best_val:
                        best_val = vl
                        save_lora(model, os.path.join(args.out_dir, "lora.pt"), ckpt_cfg)
                        print(f"  [save] {args.out_dir}/lora.pt (val_loss={vl:.4f})", flush=True)
    except KeyboardInterrupt:
        print("\n[中断] 保存当前 LoRA ...")
        save_lora(model, os.path.join(args.out_dir, "lora.pt"), ckpt_cfg)

    print("=" * 72)
    print(f"完成 | 用时 {(time.time()-t0)/60:.1f} min | 最佳 val_loss={best_val:.4f} "
          f"(ppl {math.exp(min(best_val, 20)):.2f})")
    print(f"LoRA: {args.out_dir}/lora.pt")
    print(f"写作: python sft_qwen.py --chat --adapter {args.out_dir}/lora.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
