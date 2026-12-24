# -*- coding: utf-8 -*-
"""自检：CARA v2 三个相互独立、默认关闭的开关（2026-12-24）。

开关（cabinet_bnn/bnn/attention.py 全局）：
  1) ATTN_CARA_ALIBI = "off" | "fixed" | "learned"（m0=0.30, ratio=0.65）
       logits_h(i,j) += slope_h · (j − i)，在因果掩码前、softmax 前。
  2) ATTN_CARA_GATE = 0.0；>0 时每层建 cara_gate (H,)，out_h *= gate_h。
  3) ATTN_CARA_KEY_CTX = False；True 且 keys != static 时建
       ctx_A (rank,d) / ctx_B (H,rank,64) / ctx_gamma (H,)，
       k ← normalize(k + gamma_h · (x @ ctx_Aᵀ) @ ctx_B_h)。

覆盖：
  a) 默认全关：CARA 动态（mix/param）state_dict 键与旧 CARA 完全一致、无 v2 键、
     与手算 ±1 码方向余弦/τ/因果 softmax 一致；none/B/C 全开 v2 也不受影响。
  b) ALiBi fixed：无新参数（非持久 buffer）、手算 logits + m_h·(j−i) 一致、未来权重=0；
     learned：每层 H 个参数（总 +N_layers·H）、初值等效 fixed（误差<1e-4）、
     梯度非零、m0=0 边界有限。
  c) gate：默认 0 不建；>0 每层 H 参数；输出 == off × gate；gate=1 与 off 一致；
     梯度非零；static 也支持；<=0 不建。
  d) key_ctx：参数量公式、非 nn.Linear、ctx_A/B/gamma 梯度非零、手算一致、因果性、
     gamma=0 时与关 ctx 完全一致、generate() 可跑、kv_cache 仍 raise、
     static + key_ctx=True 忽略不建（state_dict/输出与 static-off 一致）。
  e) base preset（vocab=32000, d=512, H=8, L=8, ffn=code k=8 r=32）参数实测：
     off 34,185,792；fixed +0；learned +64；gate0.1 +64；key_ctx +65,600；
     全开 learned+gate0.1+key_ctx = 34,251,520（= base + 65,600 + 64 + 64）。
  f) 结束时所有全局恢复默认（off/0.0/False/8/0.05/0.30/0.65）。
"""
from __future__ import annotations

import gc
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from cabinet_bnn.bnn import attention as A  # noqa: E402

VOCAB = 64
N_WORDS = 64
TEMP_TEST = 8.0

_V2_DEFAULTS = dict(
    ATTN_CARA_ALIBI="off",
    ATTN_CARA_ALIBI_M0=0.30,
    ATTN_CARA_ALIBI_RATIO=0.65,
    ATTN_CARA_GATE=0.0,
    ATTN_CARA_KEY_CTX=False,
    ATTN_CARA_KEY_RANK=8,
    ATTN_CARA_KEY_GAMMA=0.05,
)
_SAVED = {k: getattr(A, k) for k in (
    "ATTN_NATIVE", "ATTN_CARA_KEYS", "ATTN_NATIVE_TEMP", "ATTN_NATIVE_TOPK", *_V2_DEFAULTS)}


def set_v2(alibi="off", m0=0.30, ratio=0.65, gate=0.0, key_ctx=False, rank=8, gamma=0.05):
    A.ATTN_CARA_ALIBI = alibi
    A.ATTN_CARA_ALIBI_M0 = m0
    A.ATTN_CARA_ALIBI_RATIO = ratio
    A.ATTN_CARA_GATE = gate
    A.ATTN_CARA_KEY_CTX = key_ctx
    A.ATTN_CARA_KEY_RANK = rank
    A.ATTN_CARA_KEY_GAMMA = gamma


def default_off():
    set_v2()


def build(keys="mix", mode="CARA", n_heads=None, preset="nano"):
    """构造小模型（默认 nano，词表 64），并注入固定随机 hash 码。"""
    A.ATTN_NATIVE = mode
    A.ATTN_CARA_KEYS = keys
    A.ATTN_NATIVE_TEMP = TEMP_TEST
    kw = {}
    if n_heads is not None:
        kw["n_heads"] = n_heads
    m = A.build_transformer(vocab_size=VOCAB, n_words=N_WORDS, preset=preset,
                            ffn_mode="code", k_basis=8, rank=8, **kw)
    g = torch.Generator().manual_seed(20261224)
    codes = torch.randint(0, 2 ** 62, (N_WORDS,), generator=g, dtype=torch.int64)
    m.code_table.set_hash_from_u64(codes)
    return m


class _Capture(nn.Module):
    """替换 dropout，截获 softmax 之后的注意力权重（dropout=0 时恒等）。"""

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
def _manual_base(attn, x, ids, keys, h):
    """手算第 h 头基础 logits（未加 ALiBi、未掩码）：cos(单位q, 单位k)·τ_h。"""
    hb, pfu = attn._cara_codes(ids)
    kh = hb / 8.0
    kp = pfu
    H = attn.n_heads
    if keys == "hash":
        is_hash = True
    elif keys == "param":
        is_hash = False
    else:                                   # mix / static
        is_hash = h < H // 2
    k = kh if is_hash else kp
    if keys == "static":
        q = kh if is_hash else kp
    else:
        q = F.normalize(attn.wq(x).view(x.shape[0], x.shape[1], H, 64).transpose(1, 2),
                        dim=-1, eps=1e-8)[:, h]
    cos = torch.matmul(q, k.transpose(-2, -1))
    base = cos * attn.native_tau[h].detach()
    L, Lk = x.shape[1], ids.shape[1]
    qi = torch.arange(L).unsqueeze(1)
    ki = torch.arange(Lk).unsqueeze(0)
    return base, qi, ki


def _softmax_causal(base, qi, ki, slopes=None):
    lg = base.clone()
    if slopes is not None:
        lg = lg + slopes * (ki - qi).to(lg.dtype)
    lg = lg.masked_fill(ki > qi, float("-inf"))
    return torch.nan_to_num(F.softmax(lg, dim=-1), nan=0.0)


@torch.no_grad()
def _manual_attn_ctx(attn, x, ids, keys, h, rank):
    """手算 key_ctx 下的第 h 头注意力权重：先加残差再逐头归一化。"""
    hb, pfu = attn._cara_codes(ids)
    kh, kp = hb / 8.0, pfu
    H = attn.n_heads
    if keys == "hash":
        is_hash = True
    elif keys == "param":
        is_hash = False
    else:
        is_hash = h < H // 2
    kbase = kh if is_hash else kp
    B, L, d = x.shape
    z = torch.matmul(x.reshape(-1, d), attn.ctx_A.t()).view(B, L, rank)
    ctx = torch.matmul(z, attn.ctx_B[h])                       # (B,L,64)
    k = F.normalize(kbase + attn.ctx_gamma[h] * ctx, dim=-1, eps=1e-8)
    q = F.normalize(attn.wq(x).view(B, L, H, 64).transpose(1, 2),
                    dim=-1, eps=1e-8)[:, h]
    cos = torch.matmul(q, k.transpose(-2, -1))
    lg = cos * attn.native_tau[h].detach()
    qi = torch.arange(L).unsqueeze(1)
    ki = torch.arange(L).unsqueeze(0)
    lg = lg.masked_fill(ki > qi, float("-inf"))
    return torch.nan_to_num(F.softmax(lg, dim=-1), nan=0.0)


def _max_diff(a, b):
    return float((a - b).abs().max())


def main() -> int:
    failures: list[str] = []
    passed = 0

    def check(name, cond, detail=""):
        nonlocal passed
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
        if cond:
            passed += 1
        else:
            failures.append(name)

    try:
        # ================================================================
        # [0] 默认全关
        # ================================================================
        print("\n[0] 默认全局开关：全部关闭")
        for k, v in _V2_DEFAULTS.items():
            check(f"默认 {k} == {v!r}", getattr(A, k) == v, repr(getattr(A, k)))
        default_off()
        A.ATTN_NATIVE = "none"
        A.ATTN_CARA_KEYS = "mix"

        # ================================================================
        # [a] 默认全关：state_dict / 参数量 / 手工参考；none/B/C 不受影响
        # ================================================================
        print("\n[a] 默认全关：CARA 动态 state_dict 与旧版一致；手算参考")
        torch.manual_seed(11)
        m_none = build(mode="none")
        base_keys = list(m_none.state_dict().keys())
        n_layers = m_none.cfg.n_layers
        H = m_none.cfg.n_heads

        xa = torch.randn(2, 6, 128)
        ids_g = torch.tensor([[0, 1, 2, 3, 0, 1], [1, 2, 3, 0, 1, 0]])
        for keys in ("mix", "param"):
            default_off()
            torch.manual_seed(11)
            m = build(keys)
            m.eval()
            msd = list(m.state_dict().keys())
            # param 模式仍有动态查询投影 wq（全体 param 头）；仅 static 无 wq
            drop = {"wq", "wk", "wv", "wo"} if keys == "static" else {"wk", "wv", "wo"}
            exp = [k for k in base_keys
                   if not any(k.endswith(f".attn.{w}.weight") for w in drop)]
            exp += [f"blocks.{i}.attn.native_tau" for i in range(n_layers)]
            check(f"{keys}: state_dict 键集合 == 旧 CARA 预期（仅 wq/native_tau 差异）",
                  sorted(msd) == sorted(exp),
                  f"额外={sorted(set(msd) - set(exp))[:4]} 缺失={sorted(set(exp) - set(msd))[:4]}")
            bad = [k for k in msd
                   if any(t in k.lower() for t in ("alibi", "cara_gate", "ctx_a", "ctx_b", "ctx_gamma"))]
            check(f"{keys}: 无 alibi / cara_gate / ctx_* 键", not bad, str(bad[:4]))
            attrs = ("cara_alibi_raw", "cara_alibi_slopes", "cara_gate",
                     "ctx_A", "ctx_B", "ctx_gamma")
            check(f"{keys}: 无 v2 属性/参数",
                  all(not hasattr(b.attn, a) for b in m.blocks for a in attrs))
            # 手工参考：±1/8 码方向、归一化查询、τ_h、因果 softmax
            worst = 0.0
            for li, b in enumerate(m.blocks):
                _, cap = _capture_attn(b.attn, xa, ids_g)
                for h in range(H):
                    base, qi, ki = _manual_base(b.attn, xa, ids_g, keys, h)
                    exp_a = _softmax_causal(base, qi, ki)
                    worst = max(worst, _max_diff(cap[:, h], exp_a))
            check(f"{keys}: 手算注意力权重逐层逐头一致（max|Δ|<1e-6）", worst < 1e-6,
                  f"max|Δ|={worst:.2e}")

        # none / B / C 模式：v2 全开也不得产生新参数或改变行为
        print("\n[a2] none/B/C 模式不受 v2 开关影响")
        x_none = torch.randint(0, VOCAB, (2, 10), generator=torch.Generator().manual_seed(3))
        for mode in ("none", "B", "C"):
            default_off()
            torch.manual_seed(31)
            m0 = build(mode=mode)
            m0.eval()
            with torch.no_grad():
                lg0 = m0(x_none)[0]
            set_v2(alibi="learned", m0=0.30, ratio=0.65, gate=0.1,
                   key_ctx=True, rank=8, gamma=0.05)
            torch.manual_seed(31)
            m1 = build(mode=mode)
            m1.eval()
            with torch.no_grad():
                lg1 = m1(x_none)[0]
            k0, k1 = list(m0.state_dict().keys()), list(m1.state_dict().keys())
            same_w = all(torch.equal(m0.state_dict()[k], m1.state_dict()[k]) for k in k0)
            check(f"{mode}: v2 全开时 state_dict 键与权重和 v2 全关一致",
                  k0 == k1 and same_w)
            check(f"{mode}: v2 全开时 logits 完全一致",
                  _max_diff(lg0, lg1) == 0.0 and bool(torch.isfinite(lg1).all()),
                  f"max|Δ|={_max_diff(lg0, lg1):.2e}")
        default_off()

        # ================================================================
        # [b] ALiBi
        # ================================================================
        print("\n[b] ALiBi：fixed / learned")
        default_off()
        torch.manual_seed(21)
        m_off = build("mix")
        m_off.eval()

        set_v2(alibi="fixed", m0=0.30, ratio=0.65)
        torch.manual_seed(21)
        m_fix = build("mix")
        m_fix.eval()
        k_off, k_fix = list(m_off.state_dict().keys()), list(m_fix.state_dict().keys())
        check("fixed: state_dict 键与 off 完全一致（无新参数；buffer 非持久）", k_off == k_fix)
        check("fixed: named_parameters 与 off 完全一致",
              [n for n, _ in m_fix.named_parameters()] == [n for n, _ in m_off.named_parameters()])
        check("fixed: 权重与同种子 off 模型逐张量相等",
              all(torch.equal(m_off.state_dict()[k], m_fix.state_dict()[k]) for k in k_off))
        exp_slopes = (0.30 * (0.65 ** torch.arange(H, dtype=torch.float64))).to(torch.float32)
        worst_s = max(float((b.attn.cara_alibi_slopes - exp_slopes).abs().max()) for b in m_fix.blocks)
        check("fixed: 非持久 buffer cara_alibi_slopes == m0·ratio^h（每层）",
              worst_s < 1e-7 and all("cara_alibi_slopes" not in k for k in k_fix),
              f"max|Δ|={worst_s:.2e}, slopes={exp_slopes.tolist()}")
        worst_f, fut_f = 0.0, 0.0
        for li, b in enumerate(m_fix.blocks):
            _, cap = _capture_attn(b.attn, xa, ids_g)
            for h in range(H):
                base, qi, ki = _manual_base(b.attn, xa, ids_g, "mix", h)
                exp_a = _softmax_causal(base, qi, ki, slopes=exp_slopes[h].item())
                worst_f = max(worst_f, _max_diff(cap[:, h], exp_a))
                L = xa.shape[1]
                fut = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
                fut_f = max(fut_f, float(cap[:, h][..., fut].abs().max()))
        check("fixed: 注意力权重 == 手算 logits + m_h·(j−i) + 因果 softmax（max|Δ|<1e-6）",
              worst_f < 1e-6, f"max|Δ|={worst_f:.2e}")
        check("fixed: 未来位置权重仍精确为 0", fut_f == 0.0, f"max={fut_f:.2e}")
        _, cap_o = _capture_attn(m_off.blocks[0].attn, xa, ids_g)
        _, cap_f = _capture_attn(m_fix.blocks[0].attn, xa, ids_g)
        delta_f = _max_diff(cap_o, cap_f)
        check("fixed: 相对 off 注意力权重确有变化（非平凡）", delta_f > 1e-3,
              f"max|Δ|={delta_f:.3e}")

        # learned
        set_v2(alibi="learned", m0=0.30, ratio=0.65)
        torch.manual_seed(21)
        m_learn = build("mix")
        m_learn.eval()
        raw_names = [n for n, _ in m_learn.named_parameters() if n.endswith("cara_alibi_raw")]
        n_raw = sum(b.attn.cara_alibi_raw.numel() for b in m_learn.blocks
                    if hasattr(b.attn, "cara_alibi_raw"))
        check("learned: 每层 H 个 cara_alibi_raw（1-D），总 +N_layers·H = 8（nano）",
              len(raw_names) == n_layers and n_raw == n_layers * H
              and all(tuple(b.attn.cara_alibi_raw.shape) == (H,) for b in m_learn.blocks),
              f"keys={len(raw_names)}, numel={n_raw}")
        new_l = set(m_learn.state_dict().keys()) - set(k_off)
        exp_new_l = {f"blocks.{i}.attn.cara_alibi_raw" for i in range(n_layers)}
        check("learned: state_dict 新键仅 N_layers 个 cara_alibi_raw（无 slopes 持久键）",
              new_l == exp_new_l and not any("cara_alibi_slopes" in k for k in m_learn.state_dict()),
              str(sorted(new_l)))
        worst_init = max(float((F.softplus(b.attn.cara_alibi_raw.detach()) - exp_slopes).abs().max())
                         for b in m_learn.blocks)
        check("learned: softplus(raw) 初值 == fixed 斜率（误差 <1e-4）", worst_init < 1e-4,
              f"max|Δ|={worst_init:.2e}")
        miss, unexp = m_learn.load_state_dict(m_fix.state_dict(), strict=False)
        check("learned: 载入 fixed 权重后仅缺 cara_alibi_raw 键、无多余键",
              set(miss) == exp_new_l and len(unexp) == 0, f"missing={len(miss)} unexpected={len(unexp)}")
        x_ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]])
        with torch.no_grad():
            lg_fix = m_fix(x_ids)[0]
            lg_learn = m_learn(x_ids)[0]
        diff_init = _max_diff(lg_fix, lg_learn)
        check("learned: 初值整模型 logits 与 fixed 一致（max|Δ|<1e-4）", diff_init < 1e-4,
              f"max|Δ|={diff_init:.2e}")
        worst_l = 0.0
        for li, b in enumerate(m_learn.blocks):
            _, cap = _capture_attn(b.attn, xa, ids_g)
            for h in range(H):
                base, qi, ki = _manual_base(b.attn, xa, ids_g, "mix", h)
                sl = float(F.softplus(b.attn.cara_alibi_raw.detach())[h])
                exp_a = _softmax_causal(base, qi, ki, slopes=sl)
                worst_l = max(worst_l, _max_diff(cap[:, h], exp_a))
        check("learned: 注意力权重 == 手算 softplus(raw_h)·(j−i)（max|Δ|<1e-6）",
              worst_l < 1e-6, f"max|Δ|={worst_l:.2e}")
        m_learn.train()
        m_learn.zero_grad(set_to_none=True)
        logits_l, _ = m_learn(x_ids)
        F.cross_entropy(logits_l[:, :-1].reshape(-1, VOCAB),
                        x_ids[:, 1:].reshape(-1)).backward()
        grads_l = [b.attn.cara_alibi_raw.grad for b in m_learn.blocks]
        g_ok = all(g is not None and float(g.abs().sum()) > 0 for g in grads_l)
        check("learned: 每层 cara_alibi_raw 梯度非零", g_ok,
              f"min|g|sum={min(float(g.abs().sum()) for g in grads_l):.2e}" if g_ok else "grad=0/None")

        # m0=0 边界
        set_v2(alibi="learned", m0=0.0, ratio=0.65)
        torch.manual_seed(21)
        m_zero = build("mix")
        m_zero.eval()
        raw_z = m_zero.blocks[0].attn.cara_alibi_raw.detach()
        sl_z = F.softplus(raw_z)
        check("learned m0=0: raw 有限（无 -inf/NaN），softplus(raw)≈0（<1e-4）",
              bool(torch.isfinite(raw_z).all()) and float(sl_z.max()) < 1e-4,
              f"raw[0]={float(raw_z[0]):.3f}, max slope={float(sl_z.max()):.2e}")
        with torch.no_grad():
            lg_z = m_zero(x_ids)[0]
        check("learned m0=0: 前向 logits 有限", bool(torch.isfinite(lg_z).all()))

        # ================================================================
        # [c] 每头标量输出门控
        # ================================================================
        print("\n[c] gate：每头标量输出门控")
        default_off()
        torch.manual_seed(41)
        m_g0 = build("mix")
        m_g0.eval()
        check("gate=0（默认）: 不建 cara_gate",
              all(not hasattr(b.attn, "cara_gate") for b in m_g0.blocks))
        set_v2(gate=0.1)
        torch.manual_seed(41)
        m_g = build("mix")
        m_g.eval()
        gate_names = [n for n, _ in m_g.named_parameters() if n.endswith("cara_gate")]
        n_gate = sum(b.attn.cara_gate.numel() for b in m_g.blocks
                     if hasattr(b.attn, "cara_gate"))
        check("gate=0.1: 每层一个 cara_gate，形状 (H,)，总 +N_layers·H = 8",
              len(gate_names) == n_layers and n_gate == n_layers * H
              and all(tuple(b.attn.cara_gate.shape) == (H,) for b in m_g.blocks),
              f"keys={len(gate_names)} numel={n_gate}")
        g_vals = torch.cat([b.attn.cara_gate.detach() for b in m_g.blocks])
        check("gate=0.1: 初值全部 == 0.1", bool((g_vals == 0.1).all()), str(g_vals.tolist()))
        miss, unexp = m_g.load_state_dict(m_g0.state_dict(), strict=False)
        check("gate=0.1: 载入 off 权重仅缺 cara_gate 键",
              set(miss) == set(gate_names) and len(unexp) == 0)
        worst_g = 0.0
        for b0, bg in zip(m_g0.blocks, m_g.blocks):
            o0, _ = b0.attn(xa, token_ids=ids_g)
            og, _ = bg.attn(xa, token_ids=ids_g)
            worst_g = max(worst_g, _max_diff(og, 0.1 * o0))
        check("gate=0.1: attn 输出 == 0.1 × off 输出（逐层，max|Δ|<1e-6）",
              worst_g < 1e-6, f"max|Δ|={worst_g:.2e}")
        with torch.no_grad():
            for bg in m_g.blocks:
                bg.attn.cara_gate.fill_(1.0)
        worst_g1 = 0.0
        for b0, bg in zip(m_g0.blocks, m_g.blocks):
            o0, _ = b0.attn(xa, token_ids=ids_g)
            og, _ = bg.attn(xa, token_ids=ids_g)
            worst_g1 = max(worst_g1, _max_diff(og, o0))
        check("gate=1: attn 输出 == off 输出（max|Δ|<1e-6）", worst_g1 < 1e-6,
              f"max|Δ|={worst_g1:.2e}")
        with torch.no_grad():
            lg_g0 = m_g0(x_ids)[0]
            lg_g1 = m_g(x_ids)[0]
        check("gate=1: 整模型 logits == off（max|Δ|<1e-6）", _max_diff(lg_g0, lg_g1) < 1e-6,
              f"max|Δ|={_max_diff(lg_g0, lg_g1):.2e}")
        with torch.no_grad():
            for bg in m_g.blocks:
                bg.attn.cara_gate.fill_(0.1)
        m_g.train()
        m_g.zero_grad(set_to_none=True)
        logits_g, _ = m_g(x_ids)
        F.cross_entropy(logits_g[:, :-1].reshape(-1, VOCAB),
                        x_ids[:, 1:].reshape(-1)).backward()
        grads_g = [b.attn.cara_gate.grad for b in m_g.blocks]
        g_ok = all(g is not None and float(g.abs().sum()) > 0 for g in grads_g)
        check("gate=0.1: 每层 cara_gate 梯度非零", g_ok,
              f"min|g|sum={min(float(g.abs().sum()) for g in grads_g):.2e}" if g_ok else "grad=0/None")

        # static 也支持 gate；gate <= 0 不建
        default_off()
        torch.manual_seed(42)
        m_s0 = build("static")
        m_s0.eval()
        set_v2(gate=0.1)
        torch.manual_seed(42)
        m_sg = build("static")
        m_sg.eval()
        miss, unexp = m_sg.load_state_dict(m_s0.state_dict(), strict=False)
        check("static: gate=0.1 建 cara_gate (H,)，无 wq",
              all(tuple(b.attn.cara_gate.shape) == (H,) for b in m_sg.blocks)
              and not hasattr(m_sg.blocks[0].attn, "wq"))
        worst_sg = 0.0
        for b0, bg in zip(m_s0.blocks, m_sg.blocks):
            o0, _ = b0.attn(xa, token_ids=ids_g)
            og, _ = bg.attn(xa, token_ids=ids_g)
            worst_sg = max(worst_sg, _max_diff(og, 0.1 * o0))
        check("static: gate=0.1 输出 == 0.1 × static-off 输出（max|Δ|<1e-6）",
              worst_sg < 1e-6, f"max|Δ|={worst_sg:.2e}")
        set_v2(gate=-0.5)
        torch.manual_seed(42)
        m_sneg = build("mix")
        check("gate<0: 不建 cara_gate（仅 >0 才启用）",
              all(not hasattr(b.attn, "cara_gate") for b in m_sneg.blocks))

        # ================================================================
        # [d] key_ctx
        # ================================================================
        print("\n[d] key_ctx：低秩上下文键残差")
        default_off()
        torch.manual_seed(51)
        m_off2 = build("mix")
        m_off2.eval()
        set_v2(key_ctx=True, rank=8, gamma=0.05)
        torch.manual_seed(51)
        m_ctx = build("mix")
        m_ctx.eval()
        d_model = m_ctx.cfg.d_model
        rank = int(A.ATTN_CARA_KEY_RANK)
        per_layer = rank * d_model + H * rank * 64 + H
        n_ctx = sum(
            p.numel() for n, p in m_ctx.named_parameters()
            if any(t in n for t in ("ctx_A", "ctx_B", "ctx_gamma")))
        check(f"key_ctx: 新增参数精确 = N_layers·(rank·d + H·rank·64 + H) = {n_layers * per_layer:,}",
              n_ctx == n_layers * per_layer, f"实测 {n_ctx:,}，每层 {per_layer:,}")
        a0 = m_ctx.blocks[0].attn
        check("key_ctx: ctx_A (rank,d)、ctx_B (H,rank,64)、ctx_gamma (H,) 形状正确",
              tuple(a0.ctx_A.shape) == (rank, d_model)
              and tuple(a0.ctx_B.shape) == (H, rank, 64)
              and tuple(a0.ctx_gamma.shape) == (H,),
              f"{tuple(a0.ctx_A.shape)} {tuple(a0.ctx_B.shape)} {tuple(a0.ctx_gamma.shape)}")
        check("key_ctx: ctx_* 为 nn.Parameter 而非 nn.Linear（未被 _init_weights 重置）",
              all(isinstance(getattr(a0, nm), nn.Parameter)
                  for nm in ("ctx_A", "ctx_B", "ctx_gamma"))
              and not any(isinstance(getattr(b.attn, nm), nn.Linear)
                          for b in m_ctx.blocks for nm in ("ctx_A", "ctx_B", "ctx_gamma")))
        gA0 = torch.Generator().manual_seed(7)
        stdA = float((torch.randn(rank, d_model, generator=gA0) / math.sqrt(d_model)).std())
        gB0 = torch.Generator().manual_seed(8)
        stdB = float((torch.randn(H, rank, 64, generator=gB0) / math.sqrt(rank)).std())
        got_stdA = float(a0.ctx_A.detach().std())
        got_stdB = float(a0.ctx_B.detach().std())
        check("key_ctx: 初始化量级 ≈1/√d（A）与 1/√rank（B），非 N(0,0.02)",
              abs(got_stdA / stdA - 1.0) < 0.2 and abs(got_stdB / stdB - 1.0) < 0.25,
              f"A std={got_stdA:.4f} (期望≈{math.sqrt(1/d_model):.4f}); "
              f"B std={got_stdB:.4f} (期望≈{math.sqrt(1/rank):.4f})")
        new_ctx = set(m_ctx.state_dict().keys()) - set(m_off2.state_dict().keys())
        exp_new_ctx = set()
        for i in range(n_layers):
            exp_new_ctx |= {f"blocks.{i}.attn.ctx_A", f"blocks.{i}.attn.ctx_B",
                            f"blocks.{i}.attn.ctx_gamma"}
        check("key_ctx: state_dict 新键恰为每层 ctx_A/ctx_B/ctx_gamma",
              new_ctx == exp_new_ctx, f"新键数={len(new_ctx)}")
        miss, unexp = m_ctx.load_state_dict(m_off2.state_dict(), strict=False)
        check("key_ctx: 载入 off 权重后仅缺 ctx_* 键、无多余键",
              set(miss) == exp_new_ctx and len(unexp) == 0)

        # 手算一致
        worst_c = 0.0
        for li, b in enumerate(m_ctx.blocks):
            _, cap = _capture_attn(b.attn, xa, ids_g)
            for h in range(H):
                exp_a = _manual_attn_ctx(b.attn, xa, ids_g, "mix", h, rank)
                worst_c = max(worst_c, _max_diff(cap[:, h], exp_a))
        check("key_ctx: 注意力权重 == 手算「单位码方向 + γ·ctx 后归一化」（<1e-5）",
              worst_c < 1e-5, f"max|Δ|={worst_c:.2e}")

        # 因果性 + 非平凡 + gamma=0 等价于关 ctx
        x_c = torch.randint(0, VOCAB, (2, 16), generator=torch.Generator().manual_seed(77))
        with torch.no_grad():
            l1 = m_ctx(x_c)[0]
            x_c2 = x_c.clone()
            x_c2[:, -1] = (x_c2[:, -1] + 1) % VOCAB
            l2 = m_ctx(x_c2)[0]
        d_causal = _max_diff(l1[:, :-1], l2[:, :-1])
        check("key_ctx 因果性：改最后 token id，前 L−1 位 logits max|Δ|≈0（<1e-6）",
              d_causal < 1e-6, f"max|Δ|={d_causal:.2e}")
        with torch.no_grad():
            l_off = m_off2(x_c)[0]
        delta_ctx = _max_diff(l1, l_off)
        check("key_ctx: 相对关 ctx 输出确有变化（非平凡）", delta_ctx > 1e-5,
              f"max|Δ|={delta_ctx:.3e}")
        with torch.no_grad():
            saved_g = [b.attn.ctx_gamma.detach().clone() for b in m_ctx.blocks]
            for b in m_ctx.blocks:
                b.attn.ctx_gamma.zero_()
            lz = m_ctx(x_c)[0]
        d_zero = _max_diff(lz, l_off)
        check("key_ctx: ctx_gamma 置 0 时输出与关 ctx 完全一致（max|Δ|<1e-6）",
              d_zero < 1e-6, f"max|Δ|={d_zero:.2e}")
        with torch.no_grad():
            for b, g in zip(m_ctx.blocks, saved_g):
                b.attn.ctx_gamma.copy_(g)

        # 梯度：ctx_A / ctx_B / ctx_gamma 每层非零
        m_ctx.train()
        m_ctx.zero_grad(set_to_none=True)
        logits_c, _ = m_ctx(x_c)
        F.cross_entropy(logits_c[:, :-1].reshape(-1, VOCAB),
                        x_c[:, 1:].reshape(-1)).backward()
        for nm in ("ctx_A", "ctx_B", "ctx_gamma"):
            gs = [getattr(b.attn, nm).grad for b in m_ctx.blocks]
            ok = all(g is not None and float(g.abs().sum()) > 0 for g in gs)
            check(f"key_ctx: 每层 {nm}.grad 非零", ok,
                  f"min|g|sum={min(float(g.abs().sum()) for g in gs):.2e}" if ok else "grad=0/None")

        # generate / kv_cache raise
        m_ctx.eval()
        idx0 = torch.randint(0, VOCAB, (1, 4), generator=torch.Generator().manual_seed(99))
        out = m_ctx.generate(idx0, max_new_tokens=5, temperature=1.0, top_k=10)
        check("key_ctx: generate() 可跑，输出形状 (1,9) 且前缀保留",
              tuple(out.shape) == (1, 9) and bool((out[:, :4] == idx0).all())
              and bool(((out >= 0) & (out < VOCAB)).all()), str(tuple(out.shape)))
        raised, msg = False, ""
        try:
            m_ctx.blocks[0].attn(xa, kv_cache={"k": torch.zeros(1), "v": torch.zeros(1)},
                                 token_ids=ids_g)
        except RuntimeError as e:
            raised, msg = True, str(e)
        check("key_ctx: 传 kv_cache 仍明确 raise RuntimeError", raised and "KV cache" in msg, msg)

        # static + key_ctx=True：忽略不建，行为与 static-off 一致
        default_off()
        torch.manual_seed(52)
        m_st0 = build("static")
        m_st0.eval()
        set_v2(key_ctx=True, rank=8, gamma=0.05)
        torch.manual_seed(52)
        m_st1 = build("static")
        m_st1.eval()
        check("static + key_ctx=True: 不建 ctx_A/ctx_B/ctx_gamma（忽略）",
              all(not any(hasattr(b.attn, nm) for nm in ("ctx_A", "ctx_B", "ctx_gamma"))
                  for b in m_st1.blocks))
        check("static + key_ctx=True: state_dict 与 static-off 完全一致",
              list(m_st1.state_dict().keys()) == list(m_st0.state_dict().keys())
              and all(torch.equal(m_st0.state_dict()[k], m_st1.state_dict()[k])
                      for k in m_st0.state_dict()))
        with torch.no_grad():
            ls0 = m_st0(x_c)[0]
            ls1 = m_st1(x_c)[0]
        check("static + key_ctx=True: 输出与 static-off 完全一致",
              _max_diff(ls0, ls1) == 0.0 and bool(torch.isfinite(ls1).all()),
              f"max|Δ|={_max_diff(ls0, ls1):.2e}")

        # ================================================================
        # [e] base preset 参数实测
        # ================================================================
        print("\n[e] base preset 参数实测（CPU 构建；vocab=32000, d=512, H=8, L=8, ffn=code k=8 r=32）")
        A.ATTN_NATIVE = "CARA"
        A.ATTN_CARA_KEYS = "mix"
        A.ATTN_NATIVE_TEMP = 4.0

        def build_base():
            torch.manual_seed(0)
            return A.build_transformer(vocab_size=32000, n_words=32000, preset="base",
                                       max_len=256, ffn_mode="code", k_basis=8, rank=32)

        def count_params(m):
            return sum(p.numel() for p in m.parameters())

        counts = {}
        keys_by_tag = {}
        cases = [
            ("off", dict()),
            ("alibi_fixed", dict(alibi="fixed")),
            ("alibi_learned", dict(alibi="learned")),
            ("gate_0.1", dict(gate=0.1)),
            ("key_ctx", dict(key_ctx=True)),
            ("all_on", dict(alibi="learned", gate=0.1, key_ctx=True)),
        ]
        for tag, cfg in cases:
            default_off()
            set_v2(alibi=cfg.get("alibi", "off"), gate=cfg.get("gate", 0.0),
                   key_ctx=cfg.get("key_ctx", False))
            m = build_base()
            counts[tag] = count_params(m)
            keys_by_tag[tag] = set(m.state_dict().keys())
            del m
            gc.collect()

        BASE0 = 34_185_792
        EXPECT = {
            "off": BASE0,
            "alibi_fixed": BASE0,
            "alibi_learned": BASE0 + 8 * 8,          # +64
            "gate_0.1": BASE0 + 8 * 8,               # +64
            "key_ctx": BASE0 + 8 * 8_200,            # +65,600
            "all_on": BASE0 + 8 * 8_200 + 64 + 64,   # +65,728 = 34,251,520
        }
        for tag, _ in cases:
            check(f"base {tag}: {counts[tag]:,} == {EXPECT[tag]:,}",
                  counts[tag] == EXPECT[tag], f"实测 {counts[tag]:,}")
        check("base alibi_fixed: state_dict 键与 off 完全一致（+0 参数）",
              keys_by_tag["alibi_fixed"] == keys_by_tag["off"])
        check("base alibi_learned: 新键恰为 8 个 cara_alibi_raw",
              keys_by_tag["alibi_learned"] - keys_by_tag["off"]
              == {f"blocks.{i}.attn.cara_alibi_raw" for i in range(8)})
        check("base gate_0.1: 新键恰为 8 个 cara_gate",
              keys_by_tag["gate_0.1"] - keys_by_tag["off"]
              == {f"blocks.{i}.attn.cara_gate" for i in range(8)})
        check("base key_ctx: 新键恰为 8×3=24 个 ctx_A/ctx_B/ctx_gamma",
              len(keys_by_tag["key_ctx"] - keys_by_tag["off"]) == 24)
        check("base 全开: 新键 8×5=40 个（raw/gate/ctx_A/ctx_B/ctx_gamma）",
              len(keys_by_tag["all_on"] - keys_by_tag["off"]) == 40,
              f"{len(keys_by_tag['all_on'] - keys_by_tag['off'])}")
        inc_l = counts["alibi_learned"] - counts["off"]
        inc_g = counts["gate_0.1"] - counts["off"]
        inc_c = counts["key_ctx"] - counts["off"]
        inc_all = counts["all_on"] - counts["off"]
        check("base 全开增量 == learned + gate + key_ctx 增量之和（64+64+65,600=65,728）",
              inc_l == 64 and inc_g == 64 and inc_c == 65_600 and inc_all == inc_l + inc_g + inc_c,
              f"learned+{inc_l}, gate+{inc_g}, key_ctx+{inc_c}, all+{inc_all}")
        check("base 全开实测 34,251,520（说明：任务书所列 34,251,456 比逐项公式少 64）",
              counts["all_on"] == 34_251_520,
              f"实测 {counts['all_on']:,}；34,185,792 + 65,600 + 64 + 64 = 34,251,520")
    finally:
        for k, v in _V2_DEFAULTS.items():
            setattr(A, k, v)
        for k in ("ATTN_NATIVE", "ATTN_CARA_KEYS", "ATTN_NATIVE_TEMP", "ATTN_NATIVE_TOPK"):
            setattr(A, k, _SAVED[k])

    # ================================================================
    # [f] 全局恢复
    # ================================================================
    print("\n[f] 全局开关恢复默认")
    restored = all(getattr(A, k) == v for k, v in _V2_DEFAULTS.items())
    check("[f] v2 全局已恢复默认：off/0.0/False/8/0.05/0.30/0.65", restored,
          f"alibi={A.ATTN_CARA_ALIBI!r}, m0={A.ATTN_CARA_ALIBI_M0!r}, "
          f"ratio={A.ATTN_CARA_ALIBI_RATIO!r}, gate={A.ATTN_CARA_GATE!r}, "
          f"key_ctx={A.ATTN_CARA_KEY_CTX!r}, rank={A.ATTN_CARA_KEY_RANK!r}, "
          f"gamma={A.ATTN_CARA_KEY_GAMMA!r}")
    check("[f] 其它全局恢复：ATTN_NATIVE='none', CARA_KEYS='mix', TEMP=4.0",
          A.ATTN_NATIVE == "none" and A.ATTN_CARA_KEYS == "mix"
          and A.ATTN_NATIVE_TEMP == 4.0,
          f"native={A.ATTN_NATIVE!r}, keys={A.ATTN_CARA_KEYS!r}, temp={A.ATTN_NATIVE_TEMP!r}")

    print()
    if failures:
        print(f"  [FAIL] CARA v2 自检 {len(failures)} 项失败：")
        for f in failures:
            print(f"    - {f}")
        raise SystemExit(1)
    print(f"  [PASS] CARA v2 自检全部通过（{passed} 项）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
