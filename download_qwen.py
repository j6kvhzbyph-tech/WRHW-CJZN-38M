#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载 Qwen3-0.6B 到本地（优先国内镜像，失败回退官方源）。

    python download_qwen.py --model Qwen/Qwen3-0.6B --out models/Qwen3-0.6B
"""
import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MIRRORS = [
    "https://hf-mirror.com",
    "https://huggingface.co",
]


def try_download(model_id, out_dir, endpoint):
    os.environ["HF_ENDPOINT"] = endpoint
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    from huggingface_hub import snapshot_download

    print(f"[下载] {model_id}  <-  {endpoint}")
    return snapshot_download(
        repo_id=model_id,
        local_dir=out_dir,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model",
                        "tokenizer*", "vocab*", "merges*"],
        max_workers=4,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default="models/Qwen3-0.6B")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    last_err = None
    for ep in MIRRORS:
        try:
            path = try_download(args.model, args.out, ep)
            print(f"[OK] 已下载到 {path}")
            total = sum(os.path.getsize(os.path.join(dp, f))
                        for dp, _, fs in os.walk(args.out) for f in fs)
            print(f"[OK] 体积 {total/1e9:.2f} GB")
            return 0
        except Exception as e:  # noqa: BLE001
            print(f"[失败] {ep}: {type(e).__name__}: {str(e)[:200]}")
            last_err = e
    print(f"[ERR] 所有镜像都失败：{last_err}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
