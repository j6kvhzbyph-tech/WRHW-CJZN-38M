#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""WRHW 预训练脚本。

    python train.py --preset small --data_dir data --out_dir out
    python train.py --preset tiny --max_steps 30 --data_dir data --out_dir out_smoke   # 冒烟测试

特性：bf16 混合精度 / AdamW 分组衰减 / warmup+cosine / 梯度裁剪 / 梯度累积 /
     验证集早停 / 断点续训 / CSV 日志 / 最佳权重另存。
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict

import cpu_env  # 必须在 import torch 之前：修正容器 CPU 线程超额订阅
import torch
import torch.nn.functional as F

from model import PRESETS, ModelConfig, build_model, preset_config
from tokenizer import CharVocab
import device_utils as du

cpu_env.apply_torch_threads()

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def load_tokens(path):
    """读取 uint16 的小端 token 流。不依赖 numpy。"""
    with open(path, "rb") as f:
        buf = bytearray(f.read())
    if len(buf) % 2 != 0:
        raise ValueError(f"{path} 字节数不是 2 的倍数，文件可能损坏")
    t = torch.frombuffer(buf, dtype=torch.uint16)
    return t.to(torch.long)


def get_batch(data, batch_size, seq_len, device, gen):
    """随机采样 batch 个长度为 seq_len 的窗口，返回 (x, y)，y 是 x 右移一位。"""
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError("数据太短，无法切出 seq_len 窗口")
    offs = torch.randint(0, max_start, (batch_size,), generator=gen)
    idx = offs[:, None] + torch.arange(seq_len + 1)
    chunk = data[idx]                                    # CPU 上索引
    chunk = chunk.to(device, non_blocking=True)
    return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def evaluate(model, data, batch_size, seq_len, device, max_windows=0):
    """在验证集上按不重叠窗口算平均交叉熵。

    max_windows 用来限制评估规模：全量验证集有上百万 token，每 100 步全量评一次
    会吃掉大量算力（A100 上约占总训练时间的 40%）。截取前 N 个窗口已足够反映趋势。
    """
    model.eval()
    n_win = (len(data) - 1) // seq_len
    if max_windows and n_win > max_windows:
        n_win = max_windows
    if n_win <= 0:
        model.train()
        return float("nan")
    starts = torch.arange(0, n_win * seq_len, seq_len)
    total, count = 0.0, 0
    for i in range(0, len(starts), batch_size):
        s = starts[i:i + batch_size]
        idx = s[:, None] + torch.arange(seq_len + 1)
        chunk = data[idx].to(device)
        x, y = chunk[:, :-1], chunk[:, 1:]
        _, loss = model(x, y)
        total += loss.item() * s.numel()
        count += s.numel()
    model.train()
    return total / max(1, count)


def lr_schedule(step, base_lr, min_lr, warmup, max_steps):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if step >= max_steps:
        return min_lr
    prog = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def build_optimizer(model, lr, weight_decay, betas, eps):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)


def save_ckpt(path, model, cfg, step, epoch, val_loss, args):
    torch.save({
        "model": model.state_dict(),
        "config": asdict(cfg),
        "step": step,
        "epoch": epoch,
        "val_loss": val_loss,
        "args": vars(args),
        "format": "wrhw-v1",
    }, path)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--preset", default="small", choices=list(PRESETS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--seq_len", type=int, default=0, help="0=用 preset 默认值")
    ap.add_argument("--steps_per_epoch", type=int, default=0,
                    help="0=按 token 预算自动计算（推荐）")
    ap.add_argument("--epochs", type=float, default=12)
    ap.add_argument("--max_steps", type=int, default=0, help=">0 时覆盖 epochs，便于冒烟测试")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=-1.0, help="<0 用 preset 默认值")
    ap.add_argument("--eval_interval", type=int, default=100)
    ap.add_argument("--eval_tokens", type=int, default=300000,
                    help="每次评估最多用多少 token（0=全量。全量在大验证集上很费时）")
    ap.add_argument("--log_interval", type=int, default=20)
    ap.add_argument("--patience", type=int, default=8, help="验证集连续多少次不降就停（0=不早停）")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--compile", action="store_true", help="torch.compile 加速（首次编译较慢）")
    ap.add_argument("--grad_checkpoint", action="store_true",
                    help="梯度检查点：显存不够时开（代价约 +30%% 时间）")
    ap.add_argument("--resume", action="store_true", help="从 out_dir/last.pt 续训")
    ap.add_argument("--amp_dtype", default="auto", choices=["auto", "bf16", "fp16", "none"],
                    help="混合精度；auto=CUDA 用 bf16、Intel XPU 优先 bf16 否则 fp16")
    ap.add_argument("--no_bf16", action="store_true", help="（旧参数）等价于 --amp_dtype none")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    # ---- 设备 ----
    device = du.detect_device(args.device)
    du.configure_backends(device)
    if args.no_bf16:
        args.amp_dtype = "none"
    amp_on, amp_dtype = du.pick_amp_dtype(device, args.amp_dtype)
    scaler = None
    if amp_on and du.grad_scaler_needed(amp_dtype):
        try:
            scaler = torch.amp.GradScaler(du.dev_type(device))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] GradScaler 不可用（{e}），关闭 fp16，退回 fp32")
            amp_on, amp_dtype = False, None
    amp_desc = str(amp_dtype).replace("torch.", "") if amp_on else "fp32"

    # ---- 数据 ----
    vocab = CharVocab.load(os.path.join(args.data_dir, "vocab.json"))
    with open(os.path.join(args.data_dir, "meta.json"), "r", encoding="utf-8") as f:
        data_meta = json.load(f)
    train_data = load_tokens(os.path.join(args.data_dir, "train.bin"))
    val_data = load_tokens(os.path.join(args.data_dir, "val.bin"))

    cfg_kw = {}
    if args.dropout >= 0:
        cfg_kw["dropout"] = args.dropout
    if args.seq_len > 0:
        cfg_kw["max_seq_len"] = args.seq_len
    if args.grad_checkpoint:
        cfg_kw["grad_checkpoint"] = True
    cfg = preset_config(args.preset, len(vocab), **cfg_kw)
    seq_len = args.seq_len or cfg.max_seq_len

    # ---- 小显存防呆：Intel Arc 6GB 上 seq>512 必然 OOM（无 flash attention，O(T²)）----
    tot_mem = du.total_mem_gb(device)
    if du.dev_type(device) == "xpu" and tot_mem and tot_mem < 8 and seq_len > 512:
        if args.seq_len == 0:
            print(f"[防呆] 检测到 {tot_mem:.1f} GB 显存，自动把 seq_len 从 {seq_len} 降到 512")
            print("       原因：XPU 无 flash attention，注意力显存 O(T²)，512 以上会 OOM")
            seq_len = 512
            cfg.max_seq_len = 512
        else:
            print(f"[警告] 你显式指定了 seq_len={seq_len}，在 {tot_mem:.1f} GB 显存上很可能 OOM。")
            print("       若失败请改用 --seq_len 512 --batch_size 8")

    model = build_model(cfg).to(device)
    print("=" * 70)
    print(f"WRHW 预训练 | preset={args.preset} | device={device} ({du.device_name(device)}) "
          f"| 精度={amp_desc}")
    print("=" * 70)
    print(f"参数     总 {model.param_count():,}  非 embedding {model.param_count_non_emb():,}")
    print(f"结构     d_model={cfg.d_model} layers={cfg.n_layer} heads={cfg.n_head} "
          f"kv={cfg.n_kv_head} ffn={cfg.ffn_hidden} seq={seq_len} "
          f"tie={cfg.tie_embeddings}")
    print(f"数据     train {len(train_data):,} tok | val {len(val_data):,} tok | vocab {len(vocab)}")

    tokens_per_step = args.batch_size * args.grad_accum * seq_len
    if args.steps_per_epoch > 0:
        spe = args.steps_per_epoch
    else:
        spe = max(1, len(train_data) // tokens_per_step)
    if args.max_steps > 0:
        max_steps = args.max_steps
    else:
        max_steps = max(1, int(round(spe * args.epochs)))
    # warmup 不能超过总步数
    warmup = min(args.warmup, max(1, max_steps // 10))
    min_lr = args.lr * args.min_lr_ratio

    print(f"计划     {tokens_per_step:,} tok/step | {spe} step/epoch | "
          f"{max_steps} steps ({max_steps/spe:.1f} epoch) | "
          f"共见 {max_steps*tokens_per_step:,} tokens "
          f"({max_steps*tokens_per_step/len(train_data):.1f}x 语料)")
    print(f"优化     lr={args.lr} min_lr={min_lr:.1e} warmup={warmup} wd={args.weight_decay} "
          f"clip={args.grad_clip}")

    optimizer = build_optimizer(model, args.lr, args.weight_decay,
                                (args.beta1, args.beta2), 1e-8)

    start_step, best_val, bad_evals, best_step = 0, float("inf"), 0, 0
    last_path = os.path.join(args.out_dir, "last.pt")
    best_path = os.path.join(args.out_dir, "pretrain_best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"]) if "optimizer" in ck else None
        start_step = ck.get("step", 0)
        best_val = ck.get("best_val", float("inf"))
        print(f"[resume] 从 step {start_step} 继续")
    elif args.resume:
        print("[resume] 没找到 last.pt，从头开始")

    log_path = os.path.join(args.out_dir, "log.csv")
    new_log = not os.path.exists(log_path) or start_step == 0
    logf = open(log_path, "w" if new_log else "a", encoding="utf-8", newline="")
    logw = csv.writer(logf)
    if new_log:
        logw.writerow(["step", "epoch", "lr", "train_loss", "val_loss", "ppl",
                       "tokens_seen", "elapsed_s"])

    if args.compile and du.is_gpu(device):
        try:
            model = torch.compile(model)
            print("[compile] torch.compile 已启用")
        except Exception as e:  # noqa: BLE001
            print(f"[compile] 跳过：{e}")

    # ---- 训练循环 ----
    model.train()
    t0 = time.time()
    run_loss, run_count = 0.0, 0
    interrupted = False
    try:
        for step in range(start_step, max_steps):
            lr = lr_schedule(step, args.lr, min_lr, warmup, max_steps)
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(args.grad_accum):
                x, y = get_batch(train_data, args.batch_size, seq_len, device, gen)
                with du.amp_context(device, amp_on, amp_dtype):
                    _, loss = model(x, y)
                if scaler is not None:
                    scaler.scale(loss / args.grad_accum).backward()
                else:
                    (loss / args.grad_accum).backward()
                loss_accum += loss.item() / args.grad_accum

            if scaler is not None:
                scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            run_loss += loss_accum
            run_count += 1
            tokens_seen = (step + 1) * tokens_per_step

            if (step + 1) % args.log_interval == 0 or step == max_steps - 1:
                avg = run_loss / run_count
                el = time.time() - t0
                tps = tokens_seen / max(el, 1e-6)
                print(f"  step {step+1:>6}/{max_steps} | ep {((step+1)/spe):5.2f} | "
                      f"lr {lr:.2e} | loss {avg:.4f} | ppl {math.exp(min(avg,20)):8.2f} | "
                      f"{tps/1e3:6.1f}k tok/s | {el/60:5.1f}min", flush=True)
                run_loss, run_count = 0.0, 0

            do_eval = ((step + 1) % args.eval_interval == 0) or (step == max_steps - 1)
            if do_eval:
                val_loss = evaluate(model, val_data, max(8, args.batch_size // 2), seq_len, device,
                                    max_windows=args.eval_tokens // seq_len if args.eval_tokens else 0)
                val_ppl = math.exp(min(val_loss, 20))
                el = time.time() - t0
                print(f"  [eval] step {step+1} | val_loss {val_loss:.4f} | "
                      f"val_ppl {val_ppl:.2f} | best {min(best_val, val_loss):.4f}", flush=True)
                logw.writerow([step + 1, f"{(step+1)/spe:.3f}", f"{lr:.6e}",
                               "", f"{val_loss:.5f}", f"{val_ppl:.3f}",
                               tokens_seen, f"{el:.1f}"])
                logf.flush()
                if val_loss < best_val - 1e-4:
                    best_val, best_step, bad_evals = val_loss, step + 1, 0
                    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
                    save_ckpt(best_path, raw, cfg, step + 1, (step + 1) / spe, val_loss, args)
                    print(f"  [save] {best_path} (val_loss={val_loss:.4f})", flush=True)
                else:
                    bad_evals += 1
                    if args.patience and bad_evals >= args.patience:
                        print(f"  [early-stop] 验证集连续 {bad_evals} 次未改善，停止训练")
                        break

                raw = model._orig_mod if hasattr(model, "_orig_mod") else model
                ck = {"model": raw.state_dict(), "config": asdict(cfg), "step": step + 1,
                      "epoch": (step + 1) / spe, "val_loss": val_loss,
                      "best_val": best_val, "args": vars(args), "format": "wrhw-v1"}
                ck["optimizer"] = optimizer.state_dict()
                torch.save(ck, last_path)
    except KeyboardInterrupt:
        interrupted = True
        raw = model._orig_mod if hasattr(model, "_orig_mod") else model
        print("\n[中断] 正在保存 checkpoint ...")
        save_ckpt(last_path, raw, cfg, step + 1, (step + 1) / spe, float("nan"), args)
    except Exception as e:  # noqa: BLE001
        if "out of memory" in str(e).lower() or "bad allocation" in str(e).lower():
            du.empty_cache(device)
            print("\n[显存不足] 请降低显存占用后重试：")
            print(f"  当前 seq_len={seq_len} batch_size={args.batch_size} "
                  f"grad_accum={args.grad_accum}")
            print("  A380 (6GB) 推荐：--seq_len 512 --batch_size 8 --grad_accum 4")
            print("  预算紧张时：--batch_size 4 --grad_accum 8（等效 batch 不变，更慢一点）")
            sys.exit(2)
        raise
    finally:
        logf.close()

    el = time.time() - t0
    print("=" * 70)
    if interrupted:
        print(f"已中断。last.pt 已保存，可用 --resume 续训")
    else:
        print(f"训练完成 | 用时 {el/60:.1f} min | 最佳 val_loss={best_val:.4f} "
              f"(step {best_step}) | val_ppl={math.exp(min(best_val,20)):.2f}")
    print(f"最佳权重: {best_path}")
    print(f"日志:     {log_path}")
    print(f"下一步:   python sft.py --data_dir {args.data_dir} "
          f"--pretrain {best_path} --out_dir {args.out_dir}")


if __name__ == "__main__":
    main()
