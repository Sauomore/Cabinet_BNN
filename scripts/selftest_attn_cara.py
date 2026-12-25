# -*- coding: utf-8 -*-
"""自检：CARA 码寻址检索注意力（ATTN_NATIVE="CARA"，2026-12-24）。

覆盖：
  a) 编码约定：hb == 2·bit − 1 ∈ {−1,+1}；⟨hb_a,hb_b⟩ == 64 − 2·d_H；pfu 单位长；
     静态注意力权重与「±1 码方向余弦」手算逐头一致（不是 0/1 原始位内积）。
  b) 动态 CARA 结构：有 wq / native_tau，无 wk/wv/wo；注意力参数量 = wq + H。
  c) 前向/反向：logits 形状/有限；wq、native_tau、param_shadow、embed 均有非零梯度（mix/param）。
  d) 因果性：只改最后一个 token id，前 L−1 位 logits 不变。
  e) generate()（无 cache 全前缀路径）输出形状正确。
  f) 传 kv_cache 明确 raise RuntimeError。
  g) keys="static" 无 wq、前向有限；"hash"/"param" 前向有限，且头分配与手算一致。
  h) 旧行为回归：ATTN_NATIVE="none" 时 state_dict 仍为旧键（wq/wk/wv/wo，无新增键）。
结束时恢复全局开关（ATTN_NATIVE="none"、ATTN_CARA_KEYS="mix"、ATTN_NATIVE_TEMP=4.0）。
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cabinet_bnn.bnn import attention as A  # noqa: E402

VOCAB = 64
N_WORDS = 64
NATIVE0 = A.ATTN_NATIVE
KEYS0 = A.ATTN_CARA_KEYS
TEMP0 = A.ATTN_NATIVE_TEMP
TOPK0 = A.ATTN_NATIVE_TOPK
TEMP_TEST = 8.0                    # 训练 runner 传入 8.0；本地自检同样用 8.0


def build(keys="mix", mode="CARA", n_heads=None):
    """构造 nano 模型并注入随机 hash 码；返回模型（全局开关由调用方/外层 finally 恢复）。"""
    A.ATTN_NATIVE = mode
    A.ATTN_CARA_KEYS = keys
    A.ATTN_NATIVE_TEMP = TEMP_TEST
    kw = {}
    if n_heads is not None:
        kw["n_heads"] = n_heads
    m = A.build_transformer(vocab_size=VOCAB, n_words=N_WORDS, preset="nano",
                            ffn_mode="code", k_basis=8, rank=8, **kw)
    g = torch.Generator().manual_seed(20261224)
    codes = torch.randint(0, 2 ** 62, (N_WORDS,), generator=g, dtype=torch.int64)
    m.code_table.set_hash_from_u64(codes)
    return m


class _Capture(nn.Module):
    """替换 dropout，截获 softmax 之后的注意力权重（测试用；dropout=0 时恒等）。"""

    def __init__(self):
        super().__init__()
        self.last = None

    def forward(self, x):
        self.last = x.detach().clone()
        return x


@torch.no_grad()
def _capture_attn(attn, x, ids):
    cap = _Capture()
    old = attn.dropout
    attn.dropout = cap
    try:
        out, _ = attn(x, token_ids=ids)
    finally:
        attn.dropout = old
    return out, cap.last


@torch.no_grad()
def _manual_attn(attn, x, ids, keys, h):
    """按规格手算第 h 头的注意力权重：cos(单位 q, 单位 k)，乘 τ_h，因果掩码后 softmax。"""
    hb, pfu = attn._cara_codes(ids)
    kh = hb / 8.0
    kp = pfu
    H = attn.n_heads
    if keys == "hash":
        is_hash = True
    elif keys == "param":
        is_hash = False
    else:                                   # "mix" / "static"
        is_hash = h < H // 2
    k = kh if is_hash else kp
    if keys == "static":
        q = kh if is_hash else kp
    else:
        q = F.normalize(attn.wq(x).view(x.shape[0], x.shape[1], H, 64).transpose(1, 2),
                        dim=-1, eps=1e-8)[:, h]
    cos = torch.matmul(q, k.transpose(-2, -1))
    lg = cos * attn.native_tau[h].detach()
    L, Lk = x.shape[1], ids.shape[1]
    qi = torch.arange(L).unsqueeze(1)
    ki = torch.arange(Lk).unsqueeze(0)
    lg = lg.masked_fill(ki > qi, float("-inf"))
    return torch.nan_to_num(F.softmax(lg, dim=-1), nan=0.0)


def main():
    failures = []
    passed = 0

    def check(name, cond, detail=""):
        nonlocal passed
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
        if cond:
            passed += 1
        else:
            failures.append(name)

    try:
        torch.manual_seed(0)
        # 基线：旧行为（ATTN_NATIVE="none"）的 state_dict 键集合
        A.ATTN_NATIVE = "none"
        A.ATTN_CARA_KEYS = "mix"
        A.ATTN_NATIVE_TEMP = TEMP0
        base = A.build_transformer(vocab_size=VOCAB, n_words=N_WORDS, preset="nano",
                                   ffn_mode="code", k_basis=8, rank=8)
        base_keys = list(base.state_dict().keys())
        x = torch.randint(0, VOCAB, (2, 16))

        # ---------------- a) 编码约定 ----------------
        print("\n[a] 编码约定：HSH-64 位 → ±1；⟨s,t⟩ = 64 − 2·d_H；pfu 单位方向")
        m = build("static")
        attn0 = m.blocks[0].attn
        g = torch.Generator().manual_seed(7)
        known = torch.tensor([0, -1, 0x5555555555555555, -0x5555555555555556],
                             dtype=torch.int64)
        rand = torch.randint(0, 2 ** 62, (N_WORDS - 4,), generator=g, dtype=torch.int64)
        codes = torch.cat([known, rand])
        m.code_table.set_hash_from_u64(codes)
        ids = torch.tensor([[0, 1, 2, 3, 0, 1], [1, 2, 3, 0, 1, 0]])
        hb, pfu = attn0._cara_codes(ids)
        check("_cara_codes 形状 (...,64)", tuple(hb.shape) == (2, 6, 64) and tuple(pfu.shape) == (2, 6, 64),
              f"hb={tuple(hb.shape)} pfu={tuple(pfu.shape)}")
        check("hb 仅取 ±1（不是 0/1）", set(hb.unique().tolist()) == {-1.0, 1.0})
        exp = torch.tensor([2.0 * ((int(v) & ((1 << 64) - 1)) >> k & 1) - 1.0
                            for v in known.tolist() for k in range(64)]).view(4, 64)
        check("hb == 2·bit − 1（已知码 0 / −1 / 0x55… / 0xAA…）",
              torch.equal(hb[0, :4], exp), "0→全−1, −1→全+1, 0x55→偶+1, 0xAA→奇+1")
        check("hb[0,0] 全 −1、hb[0,1] 全 +1",
              bool((hb[0, 0] == -1).all() and (hb[0, 1] == 1).all()))
        hb1, pfu1 = attn0._cara_codes(torch.tensor([0, 1, 2, 3]))
        check("_cara_codes 支持 1D ids (M,)", tuple(hb1.shape) == (4, 64) and torch.equal(hb1, hb[0, :4]))
        # 随机两 token：⟨hb_a,hb_b⟩ == 64 − 2·d_H（低 64 位）
        a, b = 5, 37
        ua = int(codes[a].item()) & ((1 << 64) - 1)
        ub = int(codes[b].item()) & ((1 << 64) - 1)
        dh = bin(ua ^ ub).count("1")
        hb_all, _ = attn0._cara_codes(torch.arange(N_WORDS))
        dot = float((hb_all[a] * hb_all[b]).sum())
        check("随机两 token: ⟨hb_a,hb_b⟩ == 64 − 2·d_H", abs(dot - (64 - 2 * dh)) < 1e-4,
              f"dot={dot:.1f}, d_H={dh}, 64−2d_H={64 - 2 * dh}")
        # 0/1 原始位内积与 ±1 内积明确不同（token 0=全0位，token 1=全1位）
        bits0 = (hb[0, 0] + 1.0) / 2.0
        bits1 = (hb[0, 1] + 1.0) / 2.0
        raw_dot = float((bits0 * bits1).sum())
        signed_dot = float((hb[0, 0] * hb[0, 1]).sum())
        check("原始 0/1 位内积(0) ≠ ±1 编码内积(−64)：确认未混用 0/1",
              raw_dot == 0.0 and signed_dot == -64.0, f"raw={raw_dot:.1f}, signed={signed_dot:.1f}")
        # pfu 单位长度，且等于 normalize(param_shadow)
        pn = F.normalize(m.code_table.param_shadow.float(), dim=-1, eps=1e-8)[ids]
        dev = float((pfu.norm(dim=-1) - 1.0).abs().max())
        check("pfu 单位长度（偏差 <1e-5）且 == normalize(param_shadow)[ids]",
              dev < 1e-5 and torch.allclose(pfu, pn, atol=1e-6), f"max|‖pfu‖−1|={dev:.2e}")
        # 静态 mix：截获注意力权重，逐头与「±1 码方向余弦」手算比较
        xa = torch.randn(2, 6, 128)
        with torch.no_grad():
            _, cap = _capture_attn(attn0, xa, ids)
        worst = 0.0
        for h in range(m.cfg.n_heads):
            worst = max(worst, float((cap[:, h] - _manual_attn(attn0, xa, ids, "static", h)).abs().max()))
        check("静态 mix 注意力权重逐头 == 手算 ±1 余弦/τ/因果 softmax",
              worst < 1e-5, f"max|Δ|={worst:.2e}")
        # token0(全−1) 与 token1(全+1) 在 hash 头上的余弦应为 −1（若用 0/1 位会得 0）
        hb_ids = hb[0, :2]
        cos01 = float((hb_ids[0] @ hb_ids[1]) / 64.0)
        check("hash 头 cos(token0,token1) == −1（非 0/1 位的 0）", abs(cos01 + 1.0) < 1e-6,
              f"cos={cos01:.3f}")

        # ---------------- b) 动态结构 ----------------
        print("\n[b] 动态 CARA 结构：有 wq / native_tau，无 wk/wv/wo；参数量")
        m_dyn = build("mix")
        a0 = m_dyn.blocks[0].attn
        names = [n for n, _ in m_dyn.named_parameters() if n.startswith("blocks.0.attn.")]
        check("attn 参数仅 wq.weight + native_tau",
              set(names) == {"blocks.0.attn.wq.weight", "blocks.0.attn.native_tau"}, str(sorted(names)))
        check("无 wk/wv/wo 属性", not any(hasattr(a0, k) for k in ("wk", "wv", "wo")))
        check("native_tau 形状 (H,)，初值 = ATTN_NATIVE_TEMP = 8.0",
              tuple(a0.native_tau.shape) == (4,) and torch.allclose(a0.native_tau, torch.full((4,), 8.0)),
              str(a0.native_tau.tolist()))
        n_attn0 = sum(p.numel() for n, p in m_dyn.named_parameters() if n.startswith("blocks.0.attn."))
        # 默认 nano：head_dim=32 ≠ 64；wq 输出每头 64 列（H*64=256）以对齐 64 维码空间
        check("默认 nano: attn 参数量 = d*(H*64) + H = 32,772", n_attn0 == 128 * (4 * 64) + 4,
              f"{n_attn0}")
        m_d64 = build("mix", n_heads=2)       # nano 宽度、head_dim=64（与 base/tiny/small 同构）
        d, H = m_d64.cfg.d_model, m_d64.cfg.n_heads
        n_attn64 = sum(p.numel() for n, p in m_d64.named_parameters() if n.startswith("blocks.0.attn."))
        check("head_dim=64 时 attn 参数量 = d² + H（动态）", n_attn64 == d * d + H,
              f"d={d}, H={H} -> {n_attn64}")
        attn_base = A.make_cara_attention(512, 8, code_table=m_dyn.code_table)   # 独立包 CaraAttention
        n_ba = sum(p.numel() for p in attn_base.parameters())
        check("base 单层注意力参数量 = 512² + 8 = 262,152", n_ba == 262152, f"{n_ba}")

        # ---------------- c) 前向/反向 ----------------
        print("\n[c] 前向/反向：logits 形状/有限；wq、native_tau、param_shadow、embed 梯度非零")
        for keys in ("mix", "param"):
            m = build(keys)
            m.train()
            m.zero_grad(set_to_none=True)
            logits, _ = m(x)
            check(f"{keys}: logits 形状 (B,L,V) 且有限",
                  tuple(logits.shape) == (2, 16, VOCAB) and bool(torch.isfinite(logits).all()))
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1))
            loss.backward()
            atts = [blk.attn for blk in m.blocks]
            wq_ok = all(a.wq.weight.grad is not None and float(a.wq.weight.grad.abs().sum()) > 0 for a in atts)
            tau_ok = all(a.native_tau.grad is not None and float(a.native_tau.grad.abs().sum()) > 0 for a in atts)
            ps = m.code_table.param_shadow.grad
            emb = m.embed.weight.grad
            check(f"{keys}: wq.weight.grad 非零", wq_ok,
                  f"|g|={float(atts[0].wq.weight.grad.abs().sum()):.3e}")
            check(f"{keys}: native_tau.grad 非零", tau_ok,
                  f"|g|={float(atts[0].native_tau.grad.abs().sum()):.3e}")
            check(f"{keys}: param_shadow.grad 非零", ps is not None and float(ps.abs().sum()) > 0,
                  f"|g|={float(ps.abs().sum()):.3e}" if ps is not None else "grad=None")
            check(f"{keys}: embed.weight.grad 非零", emb is not None and float(emb.abs().sum()) > 0,
                  f"|g|={float(emb.abs().sum()):.3e}" if emb is not None else "grad=None")

        # ---------------- d) 因果性 ----------------
        print("\n[d] 因果性：只改最后一个 token id，前 L−1 位 logits 不变")
        m = build("mix")
        m.eval()
        with torch.no_grad():
            l1, _ = m(x)
            x2 = x.clone()
            x2[:, -1] = (x2[:, -1] + 1) % VOCAB
            l2, _ = m(x2)
        d_causal = float((l1[:, :-1] - l2[:, :-1]).abs().max())
        check("前 L−1 位 max|Δ| < 1e-6", d_causal < 1e-6, f"{d_causal:.2e}")

        # ---------------- e) generate ----------------
        print("\n[e] generate()（无 cache 全前缀路径）")
        m = build("mix")
        idx = torch.randint(0, VOCAB, (1, 4))
        out = m.generate(idx, max_new_tokens=5, temperature=1.0, top_k=10)
        check("输出形状 (1, L0+n) = (1, 9)", tuple(out.shape) == (1, 9), str(tuple(out.shape)))
        check("输出 token 合法且前缀保留",
              bool((out >= 0).all() and (out < VOCAB).all() and (out[:, :4] == idx).all()))

        # ---------------- f) kv_cache raise ----------------
        print("\n[f] kv_cache：明确 raise RuntimeError")
        m = build("mix")
        att = m.blocks[0].attn
        xh = torch.randn(2, 16, 128)
        raised, msg = False, ""
        try:
            att(xh, kv_cache={"k": torch.zeros(1), "v": torch.zeros(1)}, token_ids=x)
        except RuntimeError as e:
            raised, msg = True, str(e)
        check("直接向 attention 传 kv_cache 会 raise", raised and "KV cache" in msg, msg)
        raised2, msg2 = False, ""
        try:
            m(x, kv_caches=[{"k": torch.zeros(1), "v": torch.zeros(1)}] * m.cfg.n_layers,
              return_caches=True)
        except RuntimeError as e:
            raised2, msg2 = True, str(e)
        check("经 BNNTransformerLM.forward(kv_caches=…) 也会 raise",
              raised2 and "CARA" in msg2, msg2)

        # ---------------- g) 各 keys 模式 ----------------
        print("\n[g] keys 模式：static 无 wq；hash / param 前向有限；头分配与手算一致")
        ids_g = torch.tensor([[0, 1, 2, 3, 0, 1], [1, 2, 3, 0, 1, 0]])
        for keys in ("static", "hash", "param"):
            m = build(keys)
            att = m.blocks[0].attn
            names = [n for n, _ in m.named_parameters() if n.startswith("blocks.0.attn.")]
            if keys == "static":
                check("static: 无 wq，attn 仅 native_tau",
                      set(names) == {"blocks.0.attn.native_tau"} and not hasattr(att, "wq"),
                      str(sorted(names)))
                n_as = sum(p.numel() for p in att.parameters())
                check("static: 单层注意力参数量 = H（仅 τ）", n_as == att.n_heads, f"{n_as}")
            else:
                check(f"{keys}: 有 wq、无 wk/wv/wo",
                      hasattr(att, "wq") and not any(hasattr(att, k) for k in ("wk", "wv", "wo")))
            m.eval()
            with torch.no_grad():
                logits, _ = m(x)
            check(f"{keys}: 前向有限，形状 (B,L,V)",
                  tuple(logits.shape) == (2, 16, VOCAB) and bool(torch.isfinite(logits).all()),
                  f"logit std={float(logits.std()):.3f}")
            xa = torch.randn(2, 6, 128)
            with torch.no_grad():
                _, cap = _capture_attn(att, xa, ids_g)
            worst = 0.0
            for h in range(m.cfg.n_heads):
                worst = max(worst, float((cap[:, h] - _manual_attn(att, xa, ids_g, keys, h)).abs().max()))
            check(f"{keys}: 逐头注意力权重 == 手算（头分配正确）", worst < 1e-5,
                  f"max|Δ|={worst:.2e}")
        # static 反向：native_tau / param_shadow / embed 有梯度
        m = build("static")
        m.train()
        m.zero_grad(set_to_none=True)
        logits, _ = m(x)
        F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1)).backward()
        check("static: native_tau / param_shadow / embed 梯度非零",
              all(b.attn.native_tau.grad is not None and float(b.attn.native_tau.grad.abs().sum()) > 0
                  for b in m.blocks)
              and m.code_table.param_shadow.grad is not None
              and float(m.code_table.param_shadow.grad.abs().sum()) > 0
              and m.embed.weight.grad is not None and float(m.embed.weight.grad.abs().sum()) > 0)

        # ---------------- h) 旧行为回归 ----------------
        print("\n[h] 旧行为回归：ATTN_NATIVE='none' 状态字典不变")
        A.ATTN_NATIVE = "none"
        A.ATTN_CARA_KEYS = "static"       # 即便 CARA keys=static，none 模式下也不得影响旧模型
        A.ATTN_NATIVE_TEMP = TEMP0
        m0 = A.build_transformer(vocab_size=VOCAB, n_words=N_WORDS, preset="nano",
                                 ffn_mode="code", k_basis=8, rank=8)
        keys0 = list(m0.state_dict().keys())
        check("state_dict 键集合与基线完全一致", keys0 == base_keys)
        check("无 native_tau / CARA 新增键",
              not any("native_tau" in k for k in keys0) and not any("cara" in k.lower() for k in keys0))
        names0 = [n for n, _ in m0.named_parameters() if n.startswith("blocks.0.attn.")]
        check("blocks.0.attn 参数恰为 wq/wk/wv/wo.weight",
              set(names0) == {"blocks.0.attn.wq.weight", "blocks.0.attn.wk.weight",
                              "blocks.0.attn.wv.weight", "blocks.0.attn.wo.weight"}, str(sorted(names0)))
        m0.eval()
        with torch.no_grad():
            lg0, _ = m0(x)
        check("none 模式前向有限", bool(torch.isfinite(lg0).all()) and tuple(lg0.shape) == (2, 16, VOCAB))
    finally:
        A.ATTN_NATIVE = NATIVE0
        A.ATTN_CARA_KEYS = KEYS0
        A.ATTN_NATIVE_TEMP = TEMP0
        A.ATTN_NATIVE_TOPK = TOPK0

    restored = (A.ATTN_NATIVE == "none" and A.ATTN_CARA_KEYS == "mix"
                and A.ATTN_NATIVE_TEMP == 4.0 and A.ATTN_NATIVE_TOPK == TOPK0)
    check("全局开关已恢复：ATTN_NATIVE='none', ATTN_CARA_KEYS='mix', ATTN_NATIVE_TEMP=4.0", restored,
          f"ATTN_NATIVE={A.ATTN_NATIVE!r}, ATTN_CARA_KEYS={A.ATTN_CARA_KEYS!r}, "
          f"ATTN_NATIVE_TEMP={A.ATTN_NATIVE_TEMP!r}")

    print()
    if failures:
        print(f"  [FAIL] CARA 注意力自检 {len(failures)} 项失败：")
        for f in failures:
            print(f"    - {f}")
        raise SystemExit(1)
    print(f"  [PASS] CARA 注意力自检全部通过（{passed} 项）")


if __name__ == "__main__":
    main()
