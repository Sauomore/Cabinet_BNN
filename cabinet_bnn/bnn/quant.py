# -*- coding: utf-8 -*-
"""
三值权重量化（BitNet b1.58 式）：权重 → {−1, 0, +1}，激活保持连续。

    γ = mean(|W|)                     逐张量缩放（b1.58 的做法）
    W_q = clamp(round(W / γ), −1, 1) · γ
    反向：STE，∂W_q/∂W ≈ 1

为什么本项目能直接受益：
    码路径的前向是两次大 GEMM（x·Vᵀ 再 ·U）。三值化 U / V 之后，这两个 GEMM
    就是「三值权重 × 连续激活」的乘加 —— 正是 BitNet 想省的那部分算力。
    注意：这与「二值激活」是**相反**的取舍。前面测出二值激活要付 6% loss，
    而 b1.58 的实证是量化权重几乎不掉点。本模块用于验证这条在本架构上是否成立。

与 ACT_MODE 的关系：两者独立。论文设定是 sign 激活 + 全精度权重；
本实验是连续激活 + 三值权重。
"""

from __future__ import annotations

import torch
import torch.nn as nn

# 全局开关：由 scripts/08_train_lm.py --weight-quant ternary 打开。
# 默认关闭，库内其它调用方行为不变。
WEIGHT_QAT = False


def ternary_quant(w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """BitNet b1.58 的权重量化：逐张量 absmean 缩放 + 就近取整 + STE。"""
    gamma = w.abs().mean().clamp_min(eps)
    q = torch.clamp(torch.round(w / gamma), -1.0, 1.0) * gamma
    return w + (q - w).detach()          # 前向用 q，反向直通


class TernaryLinear(nn.Module):
    """把 nn.Linear 的权重三值化，其余行为不变（含 bias / 设备 / dtype）。"""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = ternary_quant(self.base.weight)
        b = self.base.bias
        return torch.nn.functional.linear(x, w, b)

    def extra_repr(self) -> str:
        return f"ternary, in={self.in_features}, out={self.out_features}"


def inject_ternary(model: nn.Module, targets: tuple[str, ...] = ("wq", "wk", "wv", "wo",
                                                                "w1", "w2"),
                   verbose: bool = True) -> int:
    """把指定名字的 nn.Linear 换成三值版本，返回被替换的层数。"""
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(module, child_name, TernaryLinear(child))
                replaced.append(f"{name}.{child_name}" if name else child_name)
    if verbose:
        print(f"[量化] 三值化 {len(replaced)} 个 Linear（{', '.join(targets)}）")
    return len(replaced)
