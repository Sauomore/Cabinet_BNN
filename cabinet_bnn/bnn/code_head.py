# -*- coding: utf-8 -*-
"""两层推理头原型（2026-12-24）——用码的相似度/距离产生词表概率，替换 tied embed 输出头。

思路（D10/D12 的软版本）：
  候选侧（词表每个 token w，来自 code_table）：
    · 语义码 h_w：hash_code 的 64 位 → {±1}^64（当前是随机 64 位占位；以后换真 HSH-64 语义码）
    · 关系码 p_w：param_shadow[w] ∈ R^P（浮点，余弦归一化）
  上下文侧（隐状态 h）：
    · 语义查询 q_h = W_h · h   (64 维)
    · 关系查询 q_p = W_p · h   (P 维，归一化)
  打分：
    s_h(w) = (q_h · h_w) / sqrt(64)      # 语义相似度（±1 码点积）
    s_p(w) = cos(q_p, p_w)               # 关系相似度
    logits_w = a_h · s_h(w) + a_p · s_p(w)
  softmax 下 sum = 两层乘积：∝ exp(a_h·s_h) · exp(a_p·s_p)：
    第一层（语义码）决定「哪一类」，第二层（关系码）在类里决定「具体是哪一个词」。

参数：W_h, W_p, a_h, a_p ≈ d×64×2 + 2 ≈ 66K（对比 tied embed 作为输出头：32000×512 的同一张表）。
注意：因为原本 tied_embedding 与输入共享一张表，替换后输入 embed 仍保留（16.38M）→ 总参数量基本不变，
      但输出分类不再用那张全局矩阵。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import WeightCodeTable


class TwoLayerCodeHead(nn.Module):
    def __init__(self, d_model: int, code_table: WeightCodeTable, n_words: int,
                 hash_dim: int = 64):
        super().__init__()
        self.code_table = code_table          # 共享表（值共享；state_dict 会有重复键，共享存储）
        self.n_words = n_words
        self.hash_dim = hash_dim
        self.qh = nn.Linear(d_model, hash_dim, bias=False)     # 语义查询
        self.qp = nn.Linear(d_model, hash_dim, bias=False)     # 关系查询
        self.log_t_h = nn.Parameter(torch.zeros(()))           # 语义层温度（log）
        self.log_t_p = nn.Parameter(torch.zeros(()))           # 关系层温度（log）

    def _hash_bits(self) -> torch.Tensor:
        """(N, 64) ∈ {−1,+1}：hash_code 的 64 位（bit=1→+1）。"""
        hc = self.code_table.hash_code
        shifts = torch.arange(self.hash_dim, device=hc.device)
        bits = ((hc.unsqueeze(1) >> shifts) & 1).float() * 2.0 - 1.0
        return bits

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (..., d_model) → logits (..., n_words)。全部 fp32 计算后转回 h.dtype。"""
        with torch.autocast(device_type=h.device.type, enabled=False):
            hf = h.float()
            bits = self._hash_bits()                                   # (N,64)
            qh = self.qh(hf)                                           # (...,64)
            s_h = torch.matmul(qh, bits.t()) / math.sqrt(self.hash_dim)
            p = F.normalize(self.code_table.param_shadow.float(), dim=-1, eps=1e-8)  # (N,P)
            qp = F.normalize(self.qp(hf), dim=-1, eps=1e-8)            # (...,P)
            s_p = torch.matmul(qp, p.t())                              # (...,N)
            logits = torch.exp(self.log_t_h) * s_h + torch.exp(self.log_t_p) * s_p
        return logits.to(h.dtype)
