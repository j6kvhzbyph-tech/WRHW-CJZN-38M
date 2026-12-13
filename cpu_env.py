#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""容器 CPU 线程数自动修正。

问题：在 Kubernetes / Docker 里限了 4 核，但 PyTorch 默认按「宿主机物理核数」开线程。
宿主机 64 核 → PyTorch 开 64 个 OpenMP 线程去抢 4 个 CPU，锁竞争导致性能掉到 1/15。
实测案例：4 vCPU pod 上 15M 模型只有 25 tok/s，修好后恢复到 300+ tok/s。

必须在 `import torch` **之前** import 本模块，因为 OMP_NUM_THREADS 只在
OpenMP 运行时初始化时读一次。
"""
import os


def detect_container_cores():
    """返回容器实际可用的 CPU 核数；无法判断时返回 None。"""
    # ---- cgroup v2 ----
    try:
        with open("/sys/fs/cgroup/cpu.max", "r") as f:
            quota, period = f.read().split()[:2]
        if quota != "max":
            return max(1, int(float(quota) / float(period)))
    except Exception:  # noqa: BLE001
        pass

    # ---- cgroup v1 ----
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r") as f:
            quota = int(f.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r") as f:
            period = int(f.read().strip())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except Exception:  # noqa: BLE001
        pass

    # ---- Windows 上无 cgroup，返回 None 表示不干预 ----
    return None


CONTAINER_CORES = detect_container_cores()


def _cap(s):
    try:
        return max(1, int(s))
    except (TypeError, ValueError):
        return None


if CONTAINER_CORES:
    # 尊重用户显式设置的环境变量，只在未设置时兜底
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        cur = _cap(os.environ.get(var))
        if cur is None:
            os.environ[var] = str(CONTAINER_CORES)
        elif cur > CONTAINER_CORES:
            os.environ[var] = str(CONTAINER_CORES)   # 用户设大了也要压回来


def apply_torch_threads(verbose=True):
    """import torch 之后调用，把 torch 的线程数也对齐。"""
    try:
        import torch
    except ImportError:
        return None
    if not CONTAINER_CORES:
        return torch.get_num_threads()
    prev = torch.get_num_threads()
    torch.set_num_threads(CONTAINER_CORES)
    try:
        torch.set_num_interop_threads(min(CONTAINER_CORES, 2))
    except Exception:  # noqa: BLE001  已经初始化过就会抛错，忽略
        pass
    if verbose and prev != CONTAINER_CORES:
        print(f"[CPU] 检测到容器 CPU 配额 {CONTAINER_CORES} 核，"
              f"线程数 {prev} -> {CONTAINER_CORES}（避免超额订阅导致的锁竞争）",
              flush=True)
    return torch.get_num_threads()


def summary():
    import torch
    return (f"容器配额 {CONTAINER_CORES or '未知/未限制'} 核 | "
            f"torch 线程 {torch.get_num_threads()}")
