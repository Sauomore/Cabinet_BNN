# -*- coding: utf-8 -*-
"""
手写 LoRA —— 只为「码表适应 vs LoRA」的对照实验服务，不引入 peft 依赖。

LoRA（Hu et al. 2021）：把权重更新约束成低秩增量

    W' = W + (α/r)·B A,      B ∈ R^{d_out×r},  A ∈ R^{r×d_in}

B 初始化为 0 ⇒ 初始时与基座**完全等价**（这也是对照实验要的性质：两臂出发点相同）。
只有 A、B 可训练，基座权重冻结。

本文件只做最少的、可审计的事：替换指定名字的 nn.Linear、报出可训练参数量。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """包一层冻结的 nn.Linear，输出加上低秩增量。"""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float | None = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / rank

        d_in, d_out = base.in_features, base.out_features
        # ⚠️ 必须跟随基座的 device/dtype：注入发生在 model.to(device) 之后，
        #    默认在 CPU 上建参数会导致前向时 cuda/cpu 混用而报错。
        ref = base.weight
        # A: (r, d_in) 用 kaiming，B: (d_out, r) 置零 —— 初始输出 = 基座输出
        self.lora_A = nn.Parameter(torch.empty(rank, d_in,
                                               device=ref.device, dtype=ref.dtype))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank,
                                               device=ref.device, dtype=ref.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        # (…, d_in) @ (d_in, r) @ (r, d_out)
        delta = (x @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + delta * self.scaling

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha:g}, scaling={self.scaling:g}"


def inject_lora(model: nn.Module, rank: int = 16, alpha: float | None = None,
                targets: tuple[str, ...] = ("wq", "wk", "wv", "wo", "w1", "w2"),
                verbose: bool = True) -> int:
    """把名字命中 targets 的 nn.Linear 换成 LoRALinear，返回新增的 LoRA 可训练参数量。

    注意：只改 nn.Linear。code_ffn 生成的第一层不是 nn.Linear，本就不该被 LoRA 包
    —— 那正是「码表适应」要负责的表面，两边各自动自己能动的部分。
    """
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            if child_name not in targets:
                continue
            full = f"{name}.{child_name}" if name else child_name
            setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha))
            replaced.append(full)

    n_lora = sum(p.numel() for n, p in model.named_parameters()
                 if "lora_A" in n or "lora_B" in n)
    if verbose:
        print(f"[LoRA] rank={rank} alpha={alpha if alpha is not None else rank}  "
              f"替换 {len(replaced)} 个 Linear，新增可训练参数 {n_lora:,}")
        if replaced:
            print(f"       例：{replaced[0]} … {replaced[-1]}")
    return n_lora


def freeze_base(model: nn.Module) -> None:
    """冻结所有参数（之后由调用方解冻需要训练的部分）。"""
    for p in model.parameters():
        p.requires_grad = False


def unfreeze_lora(model: nn.Module) -> int:
    """解冻 LoRA 的 A/B，返回参数量。"""
    n = 0
    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            p.requires_grad = True
            n += p.numel()
    return n


def trainable_summary(model: nn.Module) -> dict:
    """可训练参数的账：总数、按组分类。"""
    total = sum(p.numel() for p in model.parameters())
    train = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for _, p in train)
    groups = {"lora": 0, "code_table": 0, "other": 0}
    for n, p in train:
        if "lora_A" in n or "lora_B" in n:
            groups["lora"] += p.numel()
        elif "code_table" in n:
            groups["code_table"] += p.numel()
        else:
            groups["other"] += p.numel()
    return {"total": total, "trainable": n_train, "groups": groups,
            "trainable_names": [n for n, _ in train][:12]}
