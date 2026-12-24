# -*- coding: utf-8 -*-
"""自检：两层推理头 TwoLayerCodeHead（head_mode="code"，2026-12-24 原型）。

覆盖：
  1) head_mode="linear" 时存在 lm_head，无 code_head（旧行为）；
  2) head_mode="code" 时 lm_head=None，存在 code_head；参数量 = d×64×2 + 2 量级；
  3) 前向：logits 形状 (B,L,V)、有限；hash bits ∈ {−1,+1}；
  4) 反向：logits 的梯度能到 qh/qp/log_t、param_shadow、embed；
  5) 内容正确性：logits == exp(t_h)·s_h + exp(t_p)·s_p（手算 ref）。
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cabinet_bnn.bnn import attention as A  # noqa: E402


def build(head_mode):
    return A.build_transformer(vocab_size=64, n_words=64, preset="nano",
                               ffn_mode="code", k_basis=8, rank=8, head_mode=head_mode)


def main():
    torch.manual_seed(0)
    ok = 0
    # 1) linear 旧行为
    m0 = build("linear")
    assert m0.head_mode == "linear" and m0.lm_head is not None and not hasattr(m0, "code_head")
    ok += 1

    # 2) code 头
    m = build("code")
    # 默认 hash_code 全 0；训练器会重新随机生成 —— 这里手动注入随机 hash 以测位码
    g = torch.Generator().manual_seed(1)
    m.code_table.set_hash_from_u64(torch.randint(0, 2 ** 62, (64,), generator=g, dtype=torch.int64))
    assert m.head_mode == "code" and m.lm_head is None and hasattr(m, "code_head")
    ch = m.code_head
    n_head = sum(p.numel() for n_, p in ch.named_parameters() if "code_table" not in n_)
    d = m.cfg.d_model
    assert n_head == d * 64 * 2 + 2, n_head
    print(f"  [code head] 参数量 {n_head}（对比 tied embed 输出矩阵 64×{d}={64*d}）")
    ok += 1

    # 3) 前向 + bits
    x = torch.randint(0, 64, (2, 12))
    logits, _ = m(x)
    assert logits.shape == (2, 12, 64) and torch.isfinite(logits).all()
    bits = ch._hash_bits()
    assert bits.shape == (64, 64) and set(bits.unique().tolist()) == {-1.0, 1.0}
    ok += 1

    # 4) 反向
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 64), x[:, 1:].reshape(-1))
    loss.backward()
    for nm, p in [("qh", ch.qh.weight), ("qp", ch.qp.weight), ("log_t_h", ch.log_t_h), ("log_t_p", ch.log_t_p)]:
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, nm
    assert float(m.code_table.param_shadow.grad.abs().sum()) > 0
    assert float(m.embed.weight.grad.abs().sum()) > 0
    ok += 1

    # 5) 数值手算
    with torch.no_grad():
        h = torch.randn(3, d)
        out = ch(h)
        bits = ch._hash_bits()
        qh = ch.qh(h)
        ref_h = (qh @ bits.t()) / (64 ** 0.5)
        p = F.normalize(ch.code_table.param_shadow.float(), dim=-1, eps=1e-8)
        qp = F.normalize(ch.qp(h), dim=-1, eps=1e-8)
        ref_p = qp @ p.t()
        ref = torch.exp(ch.log_t_h) * ref_h + torch.exp(ch.log_t_p) * ref_p
        md = float((out - ref).abs().max())
        assert md < 1e-4, md
    ok += 1
    print(f"  [PASS] 两层推理头自检 {ok} 项通过")


if __name__ == "__main__":
    main()
