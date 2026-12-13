#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""WRHW（文人好文）模型定义。

架构 = 现代化 decoder-only Transformer：
  Pre-RMSNorm -> GQA Attention(RoPE) -> Pre-RMSNorm -> SwiGLU FFN
  权重共享（tie embeddings）：小模型必须开，能省下 vocab*d 的参数。

设计取舍说明见 README.md。
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 6000
    d_model: int = 384
    n_layer: int = 8
    n_head: int = 8
    n_kv_head: int = 4          # GQA：KV 头数少于 Q 头数，省显存省带宽
    ffn_hidden: int = 1024
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.1
    tie_embeddings: bool = True
    grad_checkpoint: bool = False   # 梯度检查点：省激活显存，代价约 +30% 时间

    def __post_init__(self):
        assert self.d_model % self.n_head == 0, "d_model 必须能被 n_head 整除"
        assert self.n_head % self.n_kv_head == 0, "n_head 必须是 n_kv_head 的整数倍"


# 三档配置。A100 80G 上都可以轻松跑，差别只在训练时长与最终效果。
PRESETS = {
    # 冒烟测试用：几十秒就能跑完，用来验证全链路无 bug
    "tiny": dict(d_model=128, n_layer=4, n_head=4, n_kv_head=2,
                 ffn_hidden=384, max_seq_len=256),
    # 主力模型：约 16M 参数，与 9000 篇 / 5.5M 字的语料量最匹配
    "small": dict(d_model=384, n_layer=8, n_head=8, n_kv_head=4,
                  ffn_hidden=1024, max_seq_len=1024),
    # 想榨干语料时用：约 39M 参数，容易过拟合，需要更多数据
    "medium": dict(d_model=512, n_layer=12, n_head=8, n_kv_head=4,
                   ffn_hidden=1408, max_seq_len=1024),
    # ---- 以下是为 0.5B 从零预训练准备的配置（需要 BPE 词表与 100B 级语料）----
    # 试跑档：约 0.11B 参数，用来在 1B token 上验证数据管线与 loss 曲线
    "0p1b": dict(d_model=768, n_layer=12, n_head=12, n_kv_head=4,
                 ffn_hidden=2048, max_seq_len=2048),
    # 目标档：约 0.51B 参数（vocab=48000 时），d=1280 / 24 层 / GQA 20:10 / FFN 3584
    "0p5b": dict(d_model=1280, n_layer=24, n_head=20, n_kv_head=10,
                 ffn_hidden=3584, max_seq_len=2048),
}


def preset_config(name, vocab_size, **overrides):
    if name not in PRESETS:
        raise KeyError(f"未知配置 {name}，可选：{list(PRESETS)}")
    kw = dict(PRESETS[name])
    kw.update(overrides)
    return ModelConfig(vocab_size=vocab_size, **kw)


# --------------------------------------------------------------------------- #
# 基础组件
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * self.weight


def precompute_rope(head_dim, seq_len, theta=10000.0):
    """返回 cos/sin，形状 (seq_len, head_dim/2)。"""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, T, hd)，cos/sin: (T, hd/2)。按相邻维度成对旋转。"""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    return torch.stack((o1, o2), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.d_model // cfg.n_head
        d = cfg.d_model
        self.q_proj = nn.Linear(d, self.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, d, bias=False)
        self._sdpa_ok = True          # 某个后端不支持 SDPA 时自动降级并记住

    @staticmethod
    def _manual_attention(q, k, v):
        """手写因果注意力：SDPA 在某后端不可用时的兜底（慢但正确）。"""
        T = q.size(-2)
        att = (q @ k.transpose(-2, -1)) / (q.size(-1) ** 0.5)
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        return att @ v

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        hd = self.head_dim
        q = self.q_proj(x).view(B, T, self.n_head, hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, hd).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_kv_head != self.n_head:
            rep = self.n_head // self.n_kv_head
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        # is_causal=True 同时完成因果掩码与下三角优化，不需要手写 mask
        if self._sdpa_ok:
            try:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            except Exception as e:  # noqa: BLE001
                print(f"[注意] SDPA 在该后端不可用（{type(e).__name__}: {e}），"
                      f"降级为手写注意力", flush=True)
                self._sdpa_ok = False
                y = self._manual_attention(q, k, v)
        else:
            y = self._manual_attention(q, k, v)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin):
        x = x + self.drop(self.attn(self.n1(x), cos, sin))
        x = x + self.drop(self.ffn(self.n2(x)))
        return x


# --------------------------------------------------------------------------- #
# 主模型
# --------------------------------------------------------------------------- #
class WRHW(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        head_dim = cfg.d_model // cfg.n_head
        cos, sin = precompute_rope(head_dim, cfg.max_seq_len, cfg.rope_theta)
        # persistent=False：不进 state_dict，checkpoint 更干净、可移植
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # GPT-2 式缩放：残差分支输出按层数缩小，防止深层爆炸
        std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=std)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _rope(self, T, device):
        if T > self.rope_cos.shape[0]:
            head_dim = self.cfg.d_model // self.cfg.n_head
            cos, sin = precompute_rope(head_dim, T, self.cfg.rope_theta)
            self.rope_cos = cos.to(device)
            self.rope_sin = sin.to(device)
        return self.rope_cos[:T], self.rope_sin[:T]

    def forward(self, idx, targets=None, logits_to_keep=0):
        B, T = idx.shape
        cos, sin = self._rope(T, idx.device)
        x = self.emb_drop(self.tok_emb(idx))
        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        x = self.norm_f(x)

        if logits_to_keep and logits_to_keep < T:
            x = x[:, -logits_to_keep:, :]
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    def param_count(self):
        return sum(p.numel() for p in self.parameters())

    def param_count_non_emb(self):
        return sum(p.numel() for n, p in self.named_parameters() if "tok_emb" not in n)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.9, top_k=40,
                 top_p=0.95, repetition_penalty=1.1, eos_id=3, max_ctx=None):
        """无 KV-cache 的简单采样。上下文超过 max_ctx 时滑动窗口丢弃最旧 token。"""
        self.eval()
        max_ctx = max_ctx or self.cfg.max_seq_len
        generated = []
        for _ in range(max_new_tokens):
            ctx = idx[:, -max_ctx:]
            logits, _ = self(ctx, logits_to_keep=1)
            # 采样统一在 CPU 上做：logits 只有 (1, vocab)，拷回来开销可忽略，
            # 而且能绕开 Intel XPU 上 multinomial/topk 的 kernel 断言问题。
            logits = logits[:, -1, :].float().cpu()

            # 重复惩罚：已出现过的 token，正 logit 除以惩罚系数、负 logit 乘以惩罚系数
            if repetition_penalty and repetition_penalty != 1.0 and generated:
                prev = torch.tensor(sorted(set(generated)), device=logits.device,
                                    dtype=torch.long)
                prev = prev[prev < logits.size(-1)]
                if prev.numel() > 0:
                    sel = logits[:, prev]
                    logits[:, prev] = torch.where(sel > 0, sel / repetition_penalty,
                                                  sel * repetition_penalty)

            nxt = torch.empty((logits.size(0), 1), dtype=torch.long, device=logits.device)
            if temperature <= 0:                       # 贪心
                nxt[:, 0] = torch.argmax(logits, dim=-1)
            else:
                logits = logits / temperature
                if top_k and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    kth = torch.topk(logits, k, dim=-1).values[:, -1:]
                    logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
                if top_p and 0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum = torch.cumsum(probs, dim=-1)
                    remove = cum - probs > top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                nxt[:, 0] = torch.multinomial(probs, num_samples=1).squeeze(-1)

            nxt = nxt.to(idx.device)
            idx = torch.cat([idx, nxt], dim=1)
            tid = int(nxt[0, 0].item())
            if tid == eos_id:
                break
            generated.append(tid)
        return idx


def cfg_to_dict(cfg: ModelConfig):
    return asdict(cfg)


def build_model(cfg: ModelConfig):
    model = WRHW(cfg)
    return model
