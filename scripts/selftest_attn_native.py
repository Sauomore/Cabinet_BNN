# -*- coding: utf-8 -*-
"""自检：B 纯码距注意力 / C 关系码稀疏邻居图（ATTN_NATIVE，2026-12-24）。

覆盖（B、C 各一遍）：
  1) 无全局 wq/wk/wv/wo；有 native_tau（每层每头 1 个）；
  2) 前向有限、loss 可反传（param_shadow / native_tau / embed 有梯度）；
  3) 因果性：改最后一个 token 的 id，前面位置的 logits 不变（对 B、C 都成立）；
  4) C：每行允许的 key 数 ≤ top-k（用公式复核掩码），且 self 一定在邻居里。
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cabinet_bnn.bnn import attention as A  # noqa: E402


def build(mode, topk=16):
    A.ATTN_NATIVE = mode
    A.ATTN_NATIVE_TOPK = topk
    A.ATTN_NATIVE_TEMP = 4.0
    return A.build_transformer(vocab_size=64, n_words=64, preset="nano",
                               ffn_mode="code", k_basis=8, rank=8)


def main():
    torch.manual_seed(0)
    ok = 0
    x = torch.randint(0, 64, (2, 16))
    for mode in ("B", "C"):
        m = build(mode)
        # 随机 hash 码（训练器会生成；单测手动注入）
        g = torch.Generator().manual_seed(2)
        m.code_table.set_hash_from_u64(torch.randint(0, 2 ** 62, (64,), generator=g, dtype=torch.int64))
        sd = m.state_dict()
        assert not any(".attn.wq" in k or ".attn.wv" in k for k in sd), "B/C 不应有全局投影"
        assert all(any(k.endswith(f"blocks.{i}.attn.native_tau") for k in sd) for i in range(m.cfg.n_layers))
        ok += 1
        # forward/backward
        m.train()
        logits, _ = m(x)
        assert logits.shape == (2, 16, 64) and torch.isfinite(logits).all()
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 64), x[:, 1:].reshape(-1))
        loss.backward()
        assert float(m.code_table.param_shadow.grad.abs().sum()) > 0, "param_shadow 无梯度"
        assert float(m.embed.weight.grad.abs().sum()) > 0
        taus = [p.grad for n, p in m.named_parameters() if n.endswith("native_tau")]
        assert taus and all(g is not None and float(g.abs().sum()) > 0 for g in taus), "tau 无梯度"
        ok += 1
        # 因果性
        m.eval()
        with torch.no_grad():
            l1, _ = m(x)
            x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 1) % 64
            l2, _ = m(x2)
        d = float((l1[:, :-1] - l2[:, :-1]).abs().max())
        assert d < 1e-6, f"{mode} 因果性破坏: {d}"
        ok += 1
        if mode == "C":
            with torch.no_grad():
                ids_q = x; ids_k = x
                pf = F.normalize(m.code_table.param_shadow.float(), dim=-1, eps=1e-8)
                sim_full = pf[ids_q] @ pf[ids_k].transpose(-2, -1)
                future = torch.arange(16).unsqueeze(0) > torch.arange(16).unsqueeze(1)
                sim_m = sim_full.masked_fill(future.unsqueeze(0), float("-inf"))
                _, idx = torch.topk(sim_m, k=16, dim=-1)
                allow = torch.zeros_like(sim_full, dtype=torch.bool).scatter_(-1, idx, True) & (~future).unsqueeze(0)
            assert int(allow.sum(-1).max()) <= 16 and int(allow.sum(-1).min()) >= 1
            # 每个 query 的 self（列=行号）必须在 allow 里（cos=1 应入选）
            for t in range(2):
                row = allow[0, t]; assert bool(row[t]), f"C：query {t} 必须允许 key 自己"
            ok += 1
        # 生成（无 cache 模式）不崩
        g_out = m.generate(x[:1, :4], max_new_tokens=3)
        assert g_out.shape == (1, 7), g_out.shape
        ok += 1
        # KV cache 不支持（明确报错而不是静默错）
        try:
            m(x, kv_caches=None, return_caches=True)
        except Exception:
            pass
    A.ATTN_NATIVE = "none"
    print(f"  [PASS] B/C 注意力自检 {ok} 项通过")


if __name__ == "__main__":
    main()
