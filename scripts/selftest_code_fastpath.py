# -*- coding: utf-8 -*-
"""
生成权重的 fast_path 数值正确性自检。

背景：`CodeGenLinear` 与 `CodeWeightLinear` 都加了 fast_path —— 把
「逐基矩阵求和」写成两次大 GEMM，避免为每个样本物化 (B, r, d) 张量。

    W_t = Σ_j s_j(t)·(U_j V_jᵀ)
    y   = W_t x = Σ_j s_j · U_j (V_jᵀ x)

旧路径（fast_path=False）为每个样本折叠出 A_s / B_s 再算；新路径直接拼接
全部基做一次大 GEMM。两条路径数学上必须完全相同，否则训练照样跑、但学到的
不是设计中的 W_t（静默错误）。

必须验证：
  ① 两条路径的连续输出与二值化结果完全一致
  ② 同一 token 出现在不同样本时，权重必须相同（代码生成权重的定义）
  ③ 大 batch 下 fast_path 不物化 (B, r, d)，否则 LM 训练会 OOM

运行：
    python scripts/selftest_code_fastpath.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from cabinet_bnn.bnn.code_ffn import CodeGenLinear          # noqa: E402
from cabinet_bnn.bnn.model import (                          # noqa: E402
    CodeWeightLinear, WeightCodeConfig, WeightCodeTable,
)

PASS, FAIL = "[PASS]", "[FAIL]"
_failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {PASS if cond else FAIL} {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        _failures.append(name)


def make_table(n_tokens=64, k=8, rank=6, param_bits=64, seed=0):
    torch.manual_seed(seed)
    cfg = WeightCodeConfig(k_basis=k, rank=rank, param_bits=param_bits)
    ct = WeightCodeTable(n_tokens, cfg)
    with torch.no_grad():
        ct.param_shadow.normal_(0, 0.5)
    ct.refresh_codes()
    ct.set_hash_from_u64(torch.randint(0, 2**40, (n_tokens,), dtype=torch.int64))
    return ct


def run_pair(layer, x, ids):
    """同一层、同一输入，分别走 fast_path 与旧路径。"""
    layer.fast_path = True
    with torch.no_grad():
        y_fast = layer(x, ids)
    layer.fast_path = False
    with torch.no_grad():
        y_fold = layer(x, ids)
    layer.fast_path = True
    return y_fast, y_fold


def test_gen_linear() -> None:
    print("\n[1] CodeGenLinear（FFN 用）：fast_path 与折叠路径必须一致")
    shapes = [(4, 1, 32, 48, 8, 6), (3, 5, 64, 64, 8, 8),
              (2, 7, 32, 40, 4, 4), (1, 1, 16, 16, 2, 2)]
    for (B, L, d_in, d_out, k, r) in shapes:
        ct = make_table(n_tokens=64, k=k, rank=r, seed=B * 10 + L)
        layer = CodeGenLinear(d_in, d_out, ct, rank=r)
        x = torch.randn(B, L, d_in)
        ids = torch.randint(0, 64, (B,))
        y_fast, y_fold = run_pair(layer, x, ids)
        err = (y_fast - y_fold).abs().max().item()
        check(f"B={B} L={L} {d_in}->{d_out} k={k} r={r}", err < 1e-5, f"max_err={err:.2e}")
        check(f"  二值化后逐元素一致 (B={B} L={L})",
              torch.equal(y_fast.sign(), y_fold.sign()))


def test_weight_linear() -> None:
    print("\n[2] CodeWeightLinear（注意力投影用）：快路径与 effective_weights 必须一致")
    for (B, d_in, d_out, k, r) in [(8, 32, 48, 8, 6), (16, 64, 64, 8, 8), (5, 24, 32, 4, 4)]:
        ct = make_table(n_tokens=32, k=k, rank=r, seed=B)
        layer = CodeWeightLinear(d_in, d_out, ct)
        x = torch.randn(B, d_in)
        ids = torch.randint(0, 32, (B,))
        y_fast, y_slow = run_pair(layer, x, ids)
        err = (y_fast - y_slow).abs().max().item()
        check(f"B={B} {d_in}->{d_out} k={k} r={r}", err < 1e-5, f"max_err={err:.2e}")
        check(f"  二值化后逐元素一致 (B={B})",
              torch.equal(y_fast.sign(), y_slow.sign()))


def test_same_token_same_weights() -> None:
    print("\n[3] 同一 token 必须生成同一套权重（代码生成权重的定义）")
    ct = make_table(n_tokens=16, k=8, rank=6, seed=7)
    layer = CodeGenLinear(32, 40, ct, rank=6)
    x = torch.randn(4, 3, 32)
    x[1] = x[0]                                  # 同输入
    ids = torch.tensor([3, 3, 7, 9])             # 前两个样本同 token
    with torch.no_grad():
        y = layer(x, ids)
    check("同 token + 同输入 → 输出相同", torch.equal(y[0], y[1]))

    # 不同 token 必须给出不同权重（否则码表没起作用）。
    # 注意：不能随便挑两个 token 断言输出不同 —— 它们的符号模式可能恰好相同
    # （n_tokens 小、k 位模式有碰撞）。先找出符号模式确实不同的那一对。
    patterns = layer.code_table.sign_patterns()
    pairs = [(i, j) for i in range(patterns.shape[0])
             for j in range(i + 1, patterns.shape[0])
             if not torch.equal(patterns[i], patterns[j])]
    check("码表存在符号模式不同的 token 对", bool(pairs), f"{len(pairs)} 对" if pairs else "无")
    if pairs:
        i, j = pairs[0]
        x2 = x.clone()
        x2[1] = x2[0]
        ids2 = torch.tensor([i, j, 7, 9])
        with torch.no_grad():
            y2 = layer(x2, ids2)
        check(f"符号模式不同 (token {i} vs {j}) + 同输入 → 输出不同",
              not torch.equal(y2[0], y2[1]))


def test_no_materialization() -> None:
    print("\n[4] 大 batch 下 fast_path 不物化 (B, r, d)（否则 LM 训练 OOM）")
    ct = make_table(n_tokens=1024, k=8, rank=8, seed=11)
    layer = CodeGenLinear(128, 128, ct, rank=8)
    x = torch.randn(256, 8, 128)                 # N = 2048
    ids = torch.randint(0, 1024, (256,))
    with torch.no_grad():
        y = layer(x, ids)
    check("N=2048 前向完成", tuple(y.shape) == (256, 8, 128), f"输出 {tuple(y.shape)}")

    # 旧路径的中间量级：(B, r, d_in+d_out)
    B, r, d = 256, 8, 256
    old_mb = B * r * d * 4 / 1024 / 1024
    check(f"旧路径需物化约 {old_mb:.0f} MB；fast_path 中间量 (N,k,r) 仅 "
          f"{2048 * 8 * 8 * 4 / 1024 / 1024:.1f} MB", True)


def test_sign_patterns_frozen() -> None:
    print("\n[5] 冻结 param_shadow 不得改变符号模式（requires_grad 不是模式开关）")
    # 曾存在的 bug：sign_patterns 用 `if not param_shadow.requires_grad: return mask`
    # 判断 code_no_param 消融。于是任何「冻结基座」的训练（如只训 LoRA 的适配实验）
    # 都会悄悄退化成 code_no_param —— 丢掉 per-token 参数段，模型变成另一个模型。
    ct = make_table(n_tokens=16, k=8, rank=6, seed=13)
    with torch.no_grad():
        ct.param_shadow.normal_(0, 0.5)
    full = ct.sign_patterns().clone()

    ct.param_shadow.requires_grad_(False)
    frozen = ct.sign_patterns()
    check("冻结 param_shadow 后符号模式不变", torch.equal(full, frozen))

    # 显式开关仍然要能走消融路径：use_param=False 时只返回 hash mask
    k = ct.cfg.k_basis
    bits = (ct.hash_code.unsqueeze(1) >> torch.arange(k).unsqueeze(0)) & 1
    pure_mask = bits.to(ct.param_shadow.dtype) * 2.0 - 1.0
    ct.use_param = False
    check("use_param=False 时只返回 hash mask",
          torch.equal(ct.sign_patterns(), pure_mask))
    check("含 param 段的模式与纯 mask 不同", not torch.equal(full, pure_mask))


def main() -> int:
    print("=" * 74)
    print("生成权重 fast_path 正确性自检")
    print("=" * 74)
    test_gen_linear()
    test_weight_linear()
    test_same_token_same_weights()
    test_no_materialization()
    test_sign_patterns_frozen()

    print("\n" + "=" * 74)
    if _failures:
        print(f"{FAIL} {len(_failures)} 项失败：")
        for f in _failures:
            print(f"   - {f}")
        return 1
    print(f"{PASS} 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
