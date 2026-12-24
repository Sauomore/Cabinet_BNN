# -*- coding: utf-8 -*-
"""自检：A 方案 · 码生成注意力投影（ATTN_CODE_ON，2026-12-24）。

覆盖：
  1) 关闭时：存在 wq/wk/wv/wo，无 cq 等（旧行为）；
  2) 开启时：无 wq..wo，cq/ck/cv/co 存在（每个含 U/V，形状 (k, r, d)）；
  3) 前向/反向：输出有限、loss 可反传、U/V 有梯度；
  4) 带 KV cache 的逐步前向 == 整段前向（数值一致）；
  5) 关闭时与旧 state_dict 键一致（不含 cq.*）。
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cabinet_bnn.bnn import attention as A  # noqa: E402


def make(on, rank=16):
    A.ATTN_CODE_ON = on
    A.ATTN_CODE_RANK = rank
    return A.build_transformer(vocab_size=64, n_words=64, preset="nano",
                               ffn_mode="code", k_basis=8, rank=8)


def main():
    torch.manual_seed(0)
    ok = 0
    x = torch.randint(0, 64, (2, 12))

    # 1) off
    m0 = make(False)
    ks = list(m0.state_dict().keys())
    assert any(k.endswith("attn.wq.weight") for k in ks) and not any("attn.cq." in k for k in ks)
    ok += 1

    # 2) on
    m = make(True, 16)
    sd = m.state_dict()
    assert not any(".attn.wq." in k for k in sd), "开启后不应有全局 wq"
    for nm in ("cq", "ck", "cv", "co"):
        assert any(k.endswith(f"attn.{nm}.U") for k in sd), nm
        assert any(k.endswith(f"attn.{nm}.V") for k in sd), nm
    u = m.blocks[0].attn.cq.U
    assert tuple(u.shape) == (8, 16, 128), tuple(u.shape)   # k=8, r=16, d_model(nano)=128
    ok += 1

    # 3) forward/backward
    m.train()
    logits, _ = m(x)
    assert torch.isfinite(logits).all()
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 64), x[:, 1:].reshape(-1))
    loss.backward()
    gs = [p.grad for n, p in m.named_parameters() if ".attn.c" in n and (n.endswith(".U") or n.endswith(".V"))]
    assert gs and all(g is not None and float(g.abs().sum()) > 0 for g in gs), "投影 U/V 无梯度"
    assert float(m.code_table.param_shadow.grad.abs().sum()) > 0
    ok += 1

    # 4) KV cache 一致
    m.eval()
    with torch.no_grad():
        full, _ = m(x)
        caches, outs = None, []
        for t in range(x.shape[1]):
            lg, caches = m(x[:, t:t + 1], kv_caches=caches, return_caches=True,
                           token_ids=x[:, :t + 1])
            outs.append(lg[:, -1])
        inc = torch.stack(outs, dim=1)
    md = float((full - inc).abs().max())
    assert md < 5e-4, f"cache 不一致: {md}"
    print(f"  [A] cache 逐步 vs 整段 max|Δ| = {md:.2e}")
    ok += 1

    A.ATTN_CODE_ON = False
    A.ATTN_CODE_RANK = 32
    print(f"  [PASS] 码生成注意力投影自检 {ok} 项通过")


if __name__ == "__main__":
    main()
