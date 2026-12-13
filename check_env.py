#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""上机前自检：确认设备、依赖、数据都就绪。支持 NVIDIA / Intel XPU / CPU。

    python check_env.py --data_dir data
"""
import argparse
import os
import platform
import shutil
import sys
import time

import cpu_env  # 必须在 import torch 之前
import device_utils as du

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    args = ap.parse_args()

    ok = True
    print("=" * 68)
    print("WRHW 环境自检")
    print("=" * 68)
    print(f"Python       {sys.version.split()[0]} ({platform.system()} {platform.machine()})")

    try:
        import torch
        print(f"PyTorch      {torch.__version__}")
        print(f"编译后端     CUDA={torch.version.cuda} | "
              f"XPU={getattr(torch.version, 'xpu', None) or getattr(torch.version, 'hip', None)}")
        cuda_ok = torch.cuda.is_available()
        xpu_ok = getattr(torch, "xpu", None) is not None and torch.xpu.is_available()
        print(f"CUDA 可用    {cuda_ok}")
        print(f"XPU 可用     {xpu_ok}" + ("" if xpu_ok else "（Intel GPU 未启用或驱动缺失）"))

        device = du.detect_device("auto")
        print(f"选用设备     {device} | {du.device_name(device)}")
        if device == "cpu":
            print("[WARN] 没有可用的 GPU 加速，训练会非常慢（只能验证代码）")
            ok = False
        else:
            idx = 0
            if device == "xpu":
                n = torch.xpu.device_count()
                for i in range(n):
                    p = torch.xpu.get_device_properties(i)
                    print(f"  [{i}] {p.name} | 显存 {p.total_memory/1024**3:.1f} GB")
            else:
                n = torch.cuda.device_count()
                for i in range(n):
                    p = torch.cuda.get_device_properties(i)
                    print(f"  [{i}] {p.name} | 显存 {p.total_memory/1024**3:.1f} GB "
                          f"| SM {p.multi_processor_count} | cc {p.major}.{p.minor}")
            tot = du.total_mem_gb(device, idx)
            if tot:
                print(f"显存可用     {tot:.1f} GB")
                if tot < 4:
                    print("[WARN] 显存 < 4GB，只能训 15M 级别的模型")
            print(f"bf16 支持    {du.bf16_supported(device)}")
            print(f"fp16 支持    {du.fp16_supported(device)}")

            # 粗测算力：bf16/fp16 大矩阵乘
            dt = torch.bfloat16 if du.bf16_supported(device) else torch.float16
            try:
                a = torch.randn(2048, 2048, device=device, dtype=dt)
                b = torch.randn(2048, 2048, device=device, dtype=dt)
                du.synchronize(device)
                t0 = time.time()
                for _ in range(10):
                    a @ b
                du.synchronize(device)
                el = time.time() - t0
                tflops = 10 * 2 * 2048 ** 3 / el / 1e12
                print(f"{str(dt).replace('torch.','')} 粗测算力  约 {tflops:.2f} TFLOPS"
                      f"（大矩阵乘，非真实训练吞吐）")
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] 矩阵乘测试失败：{e}")
                ok = False
    except ImportError:
        print("[ERR] 没有安装 torch：pip install torch")
        ok = False

    print(f"\nCPU 核心     {os.cpu_count()}")
    try:
        import torch
        print(f"CPU 线程     {cpu_env.summary()}")
    except ImportError:
        pass
    try:
        import psutil as ps
        vm = ps.virtual_memory()
        print(f"内存         总 {vm.total/1024**3:.1f} GB | 可用 {vm.available/1024**3:.1f} GB")
    except ImportError:
        pass
    total, used, free = shutil.disk_usage(".")
    print(f"磁盘         总 {total/1024**3:.1f} GB | 可用 {free/1024**3:.1f} GB")
    if free < 5 * 1024**3:
        print("[WARN] 可用磁盘不足 5 GB，checkpoint 可能写不下")
        ok = False

    print(f"\n数据目录     {args.data_dir}")
    need = ["vocab.json", "train.bin", "val.bin", "meta.json",
            "sft_train.jsonl", "sft_val.jsonl"]
    for name in need:
        p = os.path.join(args.data_dir, name)
        if os.path.exists(p):
            print(f"  [OK]   {name:18s} {os.path.getsize(p)/1e6:8.2f} MB")
        else:
            print(f"  [MISS] {name:18s} 缺失")
            ok = False

    print("\n" + ("全部就绪，可以开始训练。" if ok else "有问题，先按上面提示修复。"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
