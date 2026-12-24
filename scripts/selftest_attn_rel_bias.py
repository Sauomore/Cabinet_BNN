# -*- coding: utf-8 -*-
"""自检：注意力关系码距偏置（D 探针，2026-12-24）。

覆盖：
  1) kind="none" 时不创建 rel_bias（状态字典与旧版一致）；
  2) kind="cos"/"hamming" 时 rel_bias 存在（每层每头 1 个标量），前向/反向正常，
     梯度能到 rel_bias 与 param_shadow；
  3) 带偏置时 KV cache 逐步前向 == 整段前向（数值一致，避免关系门当年的 cache 坑）；
  4) hamming 偏置 = β·(sign(p_i)·sign(p_j)/P)：与手算一致；cos 偏置 = β·余弦：与手算一致。
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cabinet_bnn.bnn import attention as A  # noqa: E402


def _reset():
    A.REL_BIAS_KIND = "none"
    A.REL_BIAS_INIT = 0.1


def make(kind):
    A.REL_BIAS_KIND = kind
    A.REL_BIAS_INIT = 0.1
    return A.build_transformer(vocab_size=64, n_words=64, preset="nano",
                               ffn_mode="code", k_basis=8, rank=8)


def main():
    torch.manual_seed(0)
    ok = 0
    # ---- 1) none: 不建 rel_bias ----
    m0 = make("none")
    assert not any("rel_bias" in k for k in m0.state_dict()), "none 模式不应有 rel_bias"
    ok += 1

    x = torch.randint(0, 64, (2, 16))
    for kind in ("cos", "hamming"):
        m = make(kind)
        assert sum(1 for k in m.state_dict() if k.endswith("rel_bias")) == len(m.blocks), kind
        # 2) 前向 + 反向 + 梯度 ----
        m.train()
        logits, _ = m(x)
        assert torch.isfinite(logits).all()
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 64), x[:, 1:].reshape(-1))
        loss.backward()
        rbs = [(n, p) for n, p in m.named_parameters() if n.endswith("attn.rel_bias")]
        assert len(rbs) == len(m.blocks), kind
        assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for _, p in rbs), "rel_bias 无梯度"
        assert float(m.code_table.param_shadow.grad.abs().sum()) > 0, "param_shadow 无梯度"
        ok += 1

        # 3) KV cache 等价 ----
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
        assert md < 5e-4, f"{kind} cache 不一致: max|Δ|={md}"
        print(f"  [{kind}] cache 逐步 vs 整段 max|Δ| = {md:.2e}")
        ok += 1

        # 4) 偏置数值手算 ----
        att0 = m.blocks[0].attn
        tok = x[:, :8]
        sim = att0._code_rel_sim(tok)
        p = m.code_table.param_shadow
        if kind == "hamming":
            s = torch.sign(p)
            ref = (s[tok] @ s[tok].transpose(-2, -1)) / p.shape[1]
        else:
            pn = F.normalize(p.float(), dim=-1)
            ref = pn[tok] @ pn[tok].transpose(-2, -1)
        d = float((sim - ref).abs().max())
        assert d < 1e-4, f"{kind} sim 手算不符: {d}"
        assert sim.shape == (2, 8, 8)
        ok += 1

    _reset()
    print(f"  [PASS] 注意力关系码距偏置自检 {ok} 项通过")


if __name__ == "__main__":
    main()
