#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""设备无关层：同一份代码跑 CUDA / Intel XPU / CPU。

Intel Arc（XPU）路径要点：
  - IPEX 已于 2026-03 停止维护，XPU 支持全部并入上游 PyTorch（torch.xpu）
  - 自动混合精度用 device_type="xpu"，Arc 的 XMX 支持 fp16/bf16
  - torch.cuda.* 的调用（tf32、synchronize、max_memory_allocated）都要换到 torch.xpu.*
"""
import torch


def detect_device(pref="auto"):
    """auto 的优先级：CUDA > XPU > CPU（同一台机器上通常只有一个真正可用）。"""
    if pref and pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def dev_type(device):
    return str(device).split(":")[0]


def is_gpu(device):
    return dev_type(device) in ("cuda", "xpu")


def synchronize(device):
    t = dev_type(device)
    if t == "cuda":
        torch.cuda.synchronize()
    elif t == "xpu":
        torch.xpu.synchronize()


def empty_cache(device):
    t = dev_type(device)
    if t == "cuda":
        torch.cuda.empty_cache()
    elif t == "xpu":
        torch.xpu.empty_cache()


def reset_peak_mem(device):
    t = dev_type(device)
    if t == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elif t == "xpu":
        torch.xpu.reset_peak_memory_stats()


def peak_mem_gb(device):
    t = dev_type(device)
    try:
        if t == "cuda":
            return torch.cuda.max_memory_allocated() / 1024 ** 3
        if t == "xpu":
            return torch.xpu.max_memory_allocated() / 1024 ** 3
    except Exception:  # noqa: BLE001
        pass
    return None


def total_mem_gb(device, index=0):
    t = dev_type(device)
    try:
        if t == "cuda":
            return torch.cuda.get_device_properties(index).total_memory / 1024 ** 3
        if t == "xpu":
            return torch.xpu.get_device_properties(index).total_memory / 1024 ** 3
    except Exception:  # noqa: BLE001
        pass
    return None


def device_name(device, index=0):
    t = dev_type(device)
    try:
        if t == "cuda":
            return torch.cuda.get_device_name(index)
        if t == "xpu":
            return torch.xpu.get_device_name(index)
    except Exception:  # noqa: BLE001
        pass
    return t


def bf16_supported(device):
    """直接做一次 bf16 矩阵乘来判定，比查 flags 可靠（各后端字段不统一）。"""
    t = dev_type(device)
    if t == "cuda":
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:  # noqa: BLE001
            return False
    try:
        a = torch.randn(8, 8, device=device, dtype=torch.bfloat16)
        (a @ a).sum().item()
        return True
    except Exception:  # noqa: BLE001
        return False


def fp16_supported(device):
    try:
        a = torch.randn(8, 8, device=device, dtype=torch.float16)
        (a @ a).sum().item()
        return True
    except Exception:  # noqa: BLE001
        return False


def pick_amp_dtype(device, pref="auto"):
    """返回 (是否启用 autocast, dtype)。Arc 上 bf16 不支持时退回 fp16。"""
    if pref == "none" or not is_gpu(device):
        return False, None
    if pref in ("bf16", "fp16"):
        dt = torch.bfloat16 if pref == "bf16" else torch.float16
        return True, dt
    if bf16_supported(device):
        return True, torch.bfloat16
    if fp16_supported(device):
        return True, torch.float16
    return False, None


def amp_context(device, enabled, dtype):
    """统一的 autocast 上下文；不支持时退化为空上下文，不报错。"""
    if not enabled or dtype is None:
        from contextlib import nullcontext
        return nullcontext()
    return torch.autocast(device_type=dev_type(device), dtype=dtype, enabled=True)


def configure_backends(device):
    """CUDA 的 TF32 开关；XPU 上没有对应项，静默跳过。"""
    t = dev_type(device)
    if t == "cuda":
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        except Exception:  # noqa: BLE001
            pass


def grad_scaler_needed(dtype):
    """fp16 需要 GradScaler 防下溢；bf16/fp32 不需要。"""
    return dtype == torch.float16
