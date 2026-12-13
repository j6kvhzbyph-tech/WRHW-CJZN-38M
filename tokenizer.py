#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""WRHW 字符级分词器。

为什么用字符级而不是 BPE：
  1. 中文单字本身就接近最小语义单位，5M 量级语料上 BPE 的收益很小；
  2. 不需要训练分词器、不存在 OOV、不会出现「中英混切」的怪现象；
  3. 词表只有 5k 左右，embedding 参数省下来全给 Transformer 层；
  4. 调试时一眼就能把 token id 还原成文字，出错好查。
"""
import json
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class CharVocab:
    """<pad>=0 <unk>=1 <bos>=2 <eos>=3，其后为按词频排序的字符。"""

    PAD, UNK, BOS, EOS = 0, 1, 2, 3
    SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]

    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        if len(self.itos) > 65535:
            raise ValueError("词表超过 65535，无法用 uint16 存储 token")

    # ---------- 构建 / 存取 ----------
    @classmethod
    def build(cls, texts, min_count=1):
        from collections import Counter

        counter = Counter()
        for t in texts:
            counter.update(t)
        chars = [(c, n) for c, n in counter.items() if n >= min_count and c not in cls.SPECIALS]
        # 词频降序，同频按字符编码排序，保证可复现
        chars.sort(key=lambda x: (-x[1], x[0]))
        return cls(cls.SPECIALS + [c for c, _ in chars])

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return cls(obj["itos"] if isinstance(obj, dict) else obj)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f, ensure_ascii=False)

    # ---------- 编解码 ----------
    def encode(self, text, add_bos=False, add_eos=False):
        ids = [self.stoi.get(c, self.UNK) for c in text]
        if add_bos:
            ids = [self.BOS] + ids
        if add_eos:
            ids = ids + [self.EOS]
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i < len(self.itos) and i >= 4:
                out.append(self.itos[i])
            elif i == self.EOS:
                break  # 遇到 <eos> 即视为生成结束
        return "".join(out)

    def unk_rate(self, text):
        if not text:
            return 0.0
        return sum(1 for c in text if c not in self.stoi) / len(text)

    def __len__(self):
        return len(self.itos)

    def __repr__(self):
        return f"CharVocab(size={len(self.itos)})"


def prompt_wrap(prompt):
    """统一的对话前缀格式，训练和推理必须完全一致。"""
    return f"用户：{prompt}\n助手："
