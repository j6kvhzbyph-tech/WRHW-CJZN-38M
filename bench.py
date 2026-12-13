#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""算力基准：在真实机器上量出 tok/s，把"预估天数"变成确定值。

    python bench.py --preset small --vocab_size 6571 --seq_len 1024 --batch_size 32
    python bench.py --preset 0p5b --vocab_size 48000 --seq_len 2048 --batch_size 4

不读数据（用随机 token），只测「前向 + 反向 + 优化器」的真实吞吐，几分钟出结果。
支持 CUDA / Intel XPU / CPU 三种后端。
"""
import argparse
import json
import math
import sys
import time

import cpu_env  # 必须在 import torch 之前
import torch

import device_utils as du
from model import PRESETS, build_model, preset_config

cpu_env.apply_torch_threads()

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 各设备的理论峰值算力（TFLOPS），用于估算 MFU
PEAK_TFLOPS = {
    "a100": 312.0,      # A100 SXM 80G, bf16 稠密
    "h100": 989.0,      # H100 SXM, bf16
    "a380": 33.0,       # Intel Arc A380, fp16 XMX（INT8 66 TOPS 的一半）
    "4090": 330.0,      # RTX 4090, bf16（fp16 累加）
    "910b": 356.0,      # Ascend 910B, bf16
}


def guess_peak(name):
    n = (name or "").lower()
    for k, v in PEAK_TFLOPS.items():
        if k in n:
            return v
    return None


def human_hours(h):
    if h < 1:
        return f"{h*60:.0f} 分钟"
    if h < 24:
        return f"{h:.1f} 小时"
    return f"{h/24:.1f} 天"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="small", choices=list(PRESETS))
    ap.add_argument("--vocab_size", type=int, default=6571)
    ap.add_argument("--seq_len", type=int, default=0, help="0=用 preset 默认值")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup_steps", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--grad_checkpoint", action="store_true", help="开梯度检查点省显存")
    ap.add_argument("--amp_dtype", default="auto", choices=["auto", "bf16", "fp16", "none"])
    ap.add_argument("--peak_tflops", type=float, default=0.0, help="0=按设备名自动猜")
    ap.add_argument("--price_per_gpu_hour", type=float, default=8.0)
    ap.add_argument("--scale_eff_8gpu", type=float, default=0.85)
    ap.add_argument("--budgets", nargs="*", type=float, default=[0.31, 10, 40, 100],
                    help="要评估的 token 预算（单位：十亿）。0.31=当前 WRHW 12 epoch")
    args = ap.parse_args()

    device = du.detect_device(args.device)
    du.configure_backends(device)
    amp_on, amp_dtype = du.pick_amp_dtype(device, args.amp_dtype)
    amp_desc = str(amp_dtype).replace("torch.", "") if amp_on else "fp32"

    seq_len = args.seq_len or preset_config(args.preset, args.vocab_size).max_seq_len
    # 小显存防呆：Arc 6GB 上 seq>512 会 OOM（无 flash attention）
    _tot = du.total_mem_gb(device)
    if du.dev_type(device) == "xpu" and _tot and _tot < 8 and seq_len > 512 and args.seq_len == 0:
        print(f"[防呆] {_tot:.1f} GB 显存，seq_len 自动降到 512")
        seq_len = 512
    cfg = preset_config(args.preset, args.vocab_size, max_seq_len=seq_len,
                        grad_checkpoint=args.grad_checkpoint)
    model = build_model(cfg).to(device)
    n_param = model.param_count()

    dname = du.device_name(device)
    peak = args.peak_tflops or guess_peak(dname) or (guess_peak(du.dev_type(device)) or 0.0)

    print("=" * 74)
    print("WRHW 算力基准")
    print("=" * 74)
    print(f"设备      {device} | {dname}")
    print(f"配置      preset={args.preset} vocab={args.vocab_size} "
          f"d={cfg.d_model} L={cfg.n_layer} H={cfg.n_head} KV={cfg.n_kv_head} "
          f"FFN={cfg.ffn_hidden} seq={seq_len}")
    print(f"参数      {n_param:,} ({n_param/1e6:.1f} M)")
    print(f"精度      {amp_desc}")
    tot_mem = du.total_mem_gb(device)
    if tot_mem:
        print(f"显存      {tot_mem:.1f} GB")
    print(f"训练态内存预算  {n_param * 16 / 1e9:.2f} GB（权重+梯度+AdamW 状态，不含激活）")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay}, {"params": nodecay}],
                            lr=1e-4, betas=(0.9, 0.95), eps=1e-8)

    x = torch.randint(0, args.vocab_size, (args.batch_size, seq_len), device=device)
    y = torch.randint(0, args.vocab_size, (args.batch_size, seq_len), device=device)

    if du.is_gpu(device):
        du.reset_peak_mem(device)
    du.synchronize(device)

    model.train()
    times = []
    try:
        for step in range(args.steps):
            du.synchronize(device)
            t0 = time.time()
            for _ in range(args.grad_accum):
                with du.amp_context(device, amp_on, amp_dtype):
                    _, loss = model(x, y)
                (loss / args.grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            du.synchronize(device)
            dt = time.time() - t0
            if step >= args.warmup_steps:
                times.append(dt)
            if step % 5 == 0 or step == args.steps - 1:
                mem = du.peak_mem_gb(device)
                extra = f" | 峰值显存 {mem:.1f} GB" if mem else ""
                print(f"  step {step:>3}/{args.steps} | {dt*1000:8.1f} ms | "
                      f"loss {loss.item():.2f}{extra}", flush=True)
    except Exception as e:  # noqa: BLE001
        msg = str(e).lower()
        if "out of memory" in msg or "oom" in msg:
            print(f"\n[OOM] batch={args.batch_size} seq={seq_len} 显存放不下，降低 batch_size 重试")
            return 1
        raise

    if not times:
        print("[ERR] 步数太少，无法计时")
        return 1

    avg_dt = sum(times) / len(times)
    tok_per_step = args.batch_size * args.grad_accum * seq_len
    tps = tok_per_step / avg_dt
    achieved = 6 * n_param * tps            # 有效 FLOPs/s
    mfu = achieved / (peak * 1e12) if peak else None

    print("-" * 74)
    print(f"每步       {avg_dt*1000:.1f} ms | {tok_per_step:,} tokens")
    print(f"吞吐       {tps:,.0f} tokens/s")
    print(f"有效算力   {achieved/1e12:.2f} TFLOPS", end="")
    print(f" | MFU {mfu:.1%}（按峰值 {peak:.0f} TFLOPS）" if mfu else "")
    mem = du.peak_mem_gb(device)
    if mem:
        print(f"峰值显存   {mem:.1f} GB")

    print()
    print("=" * 74)
    print("按实测吞吐外推")
    if not du.is_gpu(device):
        print("[警告] 当前设备没有 GPU 加速，下面的时间只用来验证脚本逻辑")
    print("=" * 74)
    print(f"{'token 预算':>12}{'6ND FLOPs':>12}{'单卡':>14}{'8 卡':>14}"
          f"{'租金(单卡)':>12}{'bin 磁盘':>12}")
    rows = []
    for b in args.budgets:
        tokens = b * 1e9
        hours = tokens / tps / 3600
        hours8 = hours / (8 * args.scale_eff_8gpu)
        cost = hours * args.price_per_gpu_hour
        flops = 6 * n_param * tokens
        label = f"{b:.2f}B" if b < 1 else f"{b:.0f}B"
        rows.append(dict(tokens_b=b, hours_1gpu=round(hours, 2),
                         hours_8gpu=round(hours8, 2), cost_rmb=round(cost),
                         flops=flops, disk_gb=round(tokens * 2 / 1e9, 1)))
        print(f"{label:>12}{flops:>12.2e}{human_hours(hours):>14}"
              f"{human_hours(hours8):>14}{'¥%.0f' % cost:>12}{tokens*2/1e9:>10.0f} GB")

    print()
    print("原文体积参考（BPE 1.6 字/token、中文 3 字节/字）：")
    for r in rows:
        if r["tokens_b"] >= 1:
            print(f"  {r['tokens_b']:.0f}B tokens ≈ 原文 {r['tokens_b']*1e9*1.6*3/1e9:.0f} GB")

    out = dict(device=device, device_name=dname, preset=args.preset,
               vocab_size=args.vocab_size, seq_len=seq_len,
               batch_size=args.batch_size, grad_accum=args.grad_accum,
               amp=amp_desc, n_param=n_param,
               tokens_per_second=round(tps, 1),
               achieved_tflops=round(achieved / 1e12, 2),
               mfu=round(mfu, 4) if mfu else None,
               peak_mem_gb=round(mem, 2) if mem else None,
               budgets=rows)
    with open("bench_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n结果已写入 bench_result.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
