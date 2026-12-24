# -*- coding: utf-8 -*-
"""自检：CARA v3（2026-12-24 第二轮）—— 审计修复 + RELPOS 查表 + 低秩 V/O 旁路。

覆盖：
  1) 默认全关：CARA 四种 keys 的 state_dict 键与旧 CARA 完全一致（无 v2/v3 新键）；
     base param 仍 34,185,792。
  2) 局部 Generator RNG 配对：同 torch.manual_seed(1234) 下 off vs key_ctx / vo16 /
     relpos(alibi) / 全开（relpos+vo16+key_ctx+gate.1），除新增键外全部张量逐位相等；
     ctx 各层不同、跨 build 确定（不依赖全局 RNG）。
  3) key_ctx token_ids 长度校验：宽度 != L 抛 ValueError（含 "CARA key_ctx" 与两长度）；
     关 key_ctx 旧切片逻辑不变；static+key_ctx 不建 ctx、不报该错。
  4) relpos：参数量、alibi 初值表、float64 手算注意力权重、与 ALiBi fixed 初值等价、
     因果性、未来权重=0、梯度非零、zero-init 等价 off、与 fixed 叠加（zero 与双偏置）。
  5) vo：参数量/形状/零初始化、初始输出等价 off、float64 手算（含 gate 顺序与 relpos）、
     因果性、generate、kv_cache raise、Bv/Bo 首步梯度、设非零后 Av/Ao 梯度。
  6) base 参数量实测（param / +relpos / +vo16 / +gate.1 / +relpos+vo16+gate.1）；
     结束时全部全局恢复默认（含 RELPOS=False/256/"alibi"/VO_RANK=0）。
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

_DEFAULTS = dict(
    ATTN_CARA_ALIBI="off",
    ATTN_CARA_ALIBI_M0=0.30,
    ATTN_CARA_ALIBI_RATIO=0.65,
    ATTN_CARA_GATE=0.0,
    ATTN_CARA_KEY_CTX=False,
    ATTN_CARA_KEY_RANK=8,
    ATTN_CARA_KEY_GAMMA=0.05,
    ATTN_CARA_RELPOS=False,
    ATTN_CARA_RELPOS_MAX=256,
    ATTN_CARA_RELPOS_INIT="alibi",
    ATTN_CARA_VO_RANK=0,
)
_SAVED = {k: getattr(A, k) for k in (
    "ATTN_NATIVE", "ATTN_CARA_KEYS", "ATTN_NATIVE_TEMP", "ATTN_NATIVE_TOPK", *_DEFAULTS)}


def set_sw(alibi="off", m0=0.30, ratio=0.65, gate=0.0,
           key_ctx=False, rank=8, gamma=0.05,
           relpos=False, rel_pos_max=256, relpos_init="alibi", vo_rank=0):
    A.ATTN_CARA_ALIBI = alibi
    A.ATTN_CARA_ALIBI_M0 = m0
    A.ATTN_CARA_ALIBI_RATIO = ratio
    A.ATTN_CARA_GATE = gate
    A.ATTN_CARA_KEY_CTX = key_ctx
    A.ATTN_CARA_KEY_RANK = rank
    A.ATTN_CARA_KEY_GAMMA = gamma
    A.ATTN_CARA_RELPOS = relpos
    A.ATTN_CARA_RELPOS_MAX = rel_pos_max
    A.ATTN_CARA_RELPOS_INIT = relpos_init
    A.ATTN_CARA_VO_RANK = vo_rank


def build(keys="mix", mode="CARA", n_heads=None, preset="nano"):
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
def _manual_weights_f64(attn, x, ids, keys="mix", m0=0.30, ratio=0.65):
    """独立 float64 参考：±1/8 码方向、wq 归一化查询、τ、relpos(alibi) 公式、ALiBi fixed、因果 softmax。"""
    hb, pfu = attn._cara_codes(ids)
    H = attn.n_heads
    B, L, d = x.shape
    xd = x.double()
    kh = hb.double() / 8.0
    kp = pfu.double()
    if keys == "hash":
        is_hash = torch.ones(H, dtype=torch.bool)
    elif keys == "param":
        is_hash = torch.zeros(H, dtype=torch.bool)
    else:
        is_hash = torch.arange(H) < H // 2
    sel = is_hash.view(1, H, 1, 1)
    k = torch.where(sel, kh.unsqueeze(1), kp.unsqueeze(1))     # (B,H,Lk,64)
    if keys == "static":
        q = torch.where(sel, kh.unsqueeze(1), kp.unsqueeze(1))
    else:
        q = F.linear(xd, attn.wq.weight.double()).view(B, L, H, 64).transpose(1, 2)
        q = F.normalize(q, dim=-1, eps=1e-8)
    cos = torch.matmul(q, k.transpose(-2, -1))                 # (B,H,L,Lk)
    lg = cos * attn.native_tau.double().view(1, H, 1, 1)
    qi = torch.arange(L).view(1, 1, L, 1)
    ki = torch.arange(ids.shape[1]).view(1, 1, 1, -1)
    if getattr(attn, "cara_relpos", None) is not None:
        rel_max = attn.cara_relpos.shape[1]
        m = m0 * (ratio ** torch.arange(H, dtype=torch.float64)).view(1, H, 1, 1)
        dist = (qi - ki).clamp(min=0, max=rel_max - 1).double()
        lg = lg - m * dist                                    # table = −m_h·d
    if hasattr(attn, "cara_alibi_slopes"):
        sl = attn.cara_alibi_slopes.double().view(1, H, 1, 1)
        lg = lg + sl * (ki - qi).double()
    lg = lg.masked_fill(ki > qi, float("-inf"))
    return torch.nan_to_num(F.softmax(lg, dim=-1), nan=0.0)    # (B,H,L,Lk) double


@torch.no_grad()
def _manual_vo_out_f64(attn, x, ids, keys="mix", m0=0.30, ratio=0.65):
    """完整手算：value = v0 + Bv(Av x)；out = gate(att@v) + Bo(Ao gate(att@v))。"""
    att = _manual_weights_f64(attn, x, ids, keys, m0, ratio)
    H = attn.n_heads
    B, L, d = x.shape
    D = attn.head_dim
    xd = x.double()
    v = xd.view(B, L, H, D).transpose(1, 2)
    if getattr(attn, "vo_Av", None) is not None:
        r = attn.vo_Av.shape[0]
        z = (xd.reshape(-1, d) @ attn.vo_Av.double().t()).view(B, L, r)
        dv = torch.einsum("blr,hdr->bhld", z, attn.vo_Bv.double())
        v = v + dv
    out = att @ v                                               # (B,H,L,D)
    if getattr(attn, "cara_gate", None) is not None:
        out = out * attn.cara_gate.double().view(1, H, 1, 1)
    out = out.transpose(1, 2).reshape(B, L, d)
    if getattr(attn, "vo_Ao", None) is not None:
        u = out @ attn.vo_Ao.double().t()
        out = out + u @ attn.vo_Bo.double().t()
    return out.float()


def _mdf(a, b):
    return float((a - b).abs().max())


def _new_state_keys(sd_new, sd_base):
    return set(sd_new.keys()) - set(sd_base.keys())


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
        for k, v in _DEFAULTS.items():
            check(f"默认 {k} == {v!r}", getattr(A, k) == v, repr(getattr(A, k)))
        set_sw()
        A.ATTN_NATIVE = "none"

        # ================================================================
        # [1] 默认全关：四种 keys 的 state_dict 与旧 CARA 一致
        # ================================================================
        print("\n[1] 默认全关：CARA 四种 keys 的 state_dict 与旧 CARA 一致")
        torch.manual_seed(11)
        m_none = build(mode="none")
        base_keys = list(m_none.state_dict().keys())
        n_layers = m_none.cfg.n_layers
        H = m_none.cfg.n_heads
        for keys in ("mix", "hash", "param", "static"):
            set_sw()
            torch.manual_seed(11)
            m = build(keys)
            msd = list(m.state_dict().keys())
            drop = {"wq", "wk", "wv", "wo"} if keys == "static" else {"wk", "wv", "wo"}
            exp = [k for k in base_keys
                   if not any(k.endswith(f".attn.{w}.weight") for w in drop)]
            exp += [f"blocks.{i}.attn.native_tau" for i in range(n_layers)]
            check(f"{keys}: state_dict 键集合 == 旧 CARA 预期",
                  sorted(msd) == sorted(exp),
                  f"额外={sorted(set(msd) - set(exp))[:4]} 缺失={sorted(set(exp) - set(msd))[:4]}")
            bad = [k for k in msd
                   if any(t in k.lower() for t in ("alibi", "cara_gate", "ctx_a", "ctx_b",
                                                   "ctx_gamma", "cara_relpos", ".vo_"))]
            check(f"{keys}: 无 v2/v3 新参数键", not bad, str(bad[:4]))
            attrs = ("cara_alibi_raw", "cara_alibi_slopes", "cara_gate", "ctx_A", "ctx_B",
                     "ctx_gamma", "cara_relpos", "vo_Av", "vo_Bv", "vo_Ao", "vo_Bo")
            check(f"{keys}: 无 v2/v3 新属性",
                  all(not hasattr(b.attn, a) for b in m.blocks for a in attrs))
        set_sw()
        torch.manual_seed(11)
        m_base_mix = build("mix")
        n_base_default = sum(p.numel() for p in m_base_mix.parameters())
        check("nano mix 默认参数（参考量）", n_base_default > 0, f"{n_base_default:,}")

        # ================================================================
        # [2] RNG 配对：局部 Generator 不耗全局 RNG、确定、跨层不同
        # ================================================================
        print("\n[2] RNG 配对：同 seed 下 off vs 各开关 on，非新增张量逐位相等")
        set_sw()
        torch.manual_seed(1234)
        m_off = build("param")
        sd_off = m_off.state_dict()

        # (a) key_ctx on
        set_sw(key_ctx=True, rank=8, gamma=0.05)
        torch.manual_seed(1234)
        m_ctx = build("param")
        sd_ctx = m_ctx.state_dict()
        diff = [k for k in sd_off if not torch.equal(sd_off[k], sd_ctx[k])]
        new_ctx = _new_state_keys(sd_ctx, sd_off)
        exp_ctx = {f"blocks.{i}.attn.{n}" for i in range(n_layers)
                   for n in ("ctx_A", "ctx_B", "ctx_gamma")}
        check("off vs key_ctx on: 除 ctx_A/ctx_B/ctx_gamma 外全部张量逐位相等",
              not diff and new_ctx == exp_ctx,
              f"diff={diff[:4]}, new_keys={len(new_ctx)}")
        check("key_ctx: 不同层 ctx_A/ctx_B 不同",
              not torch.equal(m_ctx.blocks[0].attn.ctx_A, m_ctx.blocks[1].attn.ctx_A)
              and not torch.equal(m_ctx.blocks[0].attn.ctx_B, m_ctx.blocks[1].attn.ctx_B))
        torch.manual_seed(99)
        m_ctx_b = build("param")
        check("key_ctx: 跨 build（不同全局 seed）ctx_A/ctx_B 逐位确定",
              all(torch.equal(getattr(m_ctx.blocks[i].attn, n),
                              getattr(m_ctx_b.blocks[i].attn, n))
                  for i in range(n_layers) for n in ("ctx_A", "ctx_B")))

        # (b) vo rank 16
        set_sw(vo_rank=16)
        torch.manual_seed(1234)
        m_vo = build("param")
        sd_vo = m_vo.state_dict()
        diff = [k for k in sd_off if not torch.equal(sd_off[k], sd_vo[k])]
        new_vo = _new_state_keys(sd_vo, sd_off)
        exp_vo = {f"blocks.{i}.attn.{n}" for i in range(n_layers)
                  for n in ("vo_Av", "vo_Bv", "vo_Ao", "vo_Bo")}
        check("off vs vo16 on: 除 vo_Av/vo_Bv/vo_Ao/vo_Bo 外全部张量逐位相等",
              not diff and new_vo == exp_vo, f"diff={diff[:4]}, new_keys={len(new_vo)}")
        check("vo: 不同层 vo_Av/vo_Ao 不同、同 seed 跨 build 确定",
              not torch.equal(m_vo.blocks[0].attn.vo_Av, m_vo.blocks[1].attn.vo_Av)
              and not torch.equal(m_vo.blocks[0].attn.vo_Ao, m_vo.blocks[1].attn.vo_Ao))
        torch.manual_seed(99)
        m_vo_b = build("param")
        check("vo: 跨 build（不同全局 seed）vo_Av/vo_Ao 逐位确定",
              all(torch.equal(getattr(m_vo.blocks[i].attn, n),
                              getattr(m_vo_b.blocks[i].attn, n))
                  for i in range(n_layers) for n in ("vo_Av", "vo_Ao")))

        # (c) relpos on (alibi init)
        set_sw(relpos=True, rel_pos_max=16)
        torch.manual_seed(1234)
        m_rp = build("param")
        sd_rp = m_rp.state_dict()
        diff = [k for k in sd_off if not torch.equal(sd_off[k], sd_rp[k])]
        new_rp = _new_state_keys(sd_rp, sd_off)
        exp_rp = {f"blocks.{i}.attn.cara_relpos" for i in range(n_layers)}
        check("off vs relpos on: 除 cara_relpos 外全部张量逐位相等",
              not diff and new_rp == exp_rp, f"diff={diff[:4]}, new_keys={len(new_rp)}")
        torch.manual_seed(99)
        m_rp_b = build("param")
        check("relpos: 跨 build（不同全局 seed）各层 cara_relpos 逐位确定",
              all(torch.equal(m_rp.blocks[i].attn.cara_relpos,
                              m_rp_b.blocks[i].attn.cara_relpos)
                  for i in range(n_layers)))

        # (d) all on: relpos + vo16 + key_ctx + gate 0.1
        set_sw(relpos=True, rel_pos_max=16, vo_rank=16, key_ctx=True, gate=0.1)
        torch.manual_seed(1234)
        m_all = build("param")
        sd_all = m_all.state_dict()
        diff = [k for k in sd_off if not torch.equal(sd_off[k], sd_all[k])]
        new_all = _new_state_keys(sd_all, sd_off)
        exp_all = {f"blocks.{i}.attn.{n}" for i in range(n_layers)
                   for n in ("cara_relpos", "vo_Av", "vo_Bv", "vo_Ao", "vo_Bo",
                             "ctx_A", "ctx_B", "ctx_gamma", "cara_gate")}
        check("off vs 全开(relpos+vo16+key_ctx+gate.1): 除新增键外全部张量逐位相等",
              not diff and new_all == exp_all,
              f"diff={diff[:4]}, new={len(new_all)}, exp={len(exp_all)}")
        set_sw()

        # ================================================================
        # [3] key_ctx token_ids 长度校验
        # ================================================================
        print("\n[3] key_ctx token_ids 长度校验")
        set_sw(key_ctx=True, rank=8, gamma=0.05)
        torch.manual_seed(21)
        m_k = build("param")
        m_k.eval()
        att_k = m_k.blocks[0].attn
        x6 = torch.randn(2, 6, 128)

        def _try_ids(ids):
            try:
                with torch.no_grad():
                    out, _ = att_k(x6, token_ids=ids)
                return None, out
            except ValueError as e:
                return str(e), None

        msg4, _ = _try_ids(torch.randint(0, VOCAB, (2, 4)))
        msg8, _ = _try_ids(torch.randint(0, VOCAB, (2, 8)))
        check("key_ctx on: token_ids 宽 4、L=6 → ValueError 含 'CARA key_ctx' 与 4/6",
              msg4 is not None and "CARA key_ctx" in msg4 and "4" in msg4 and "6" in msg4,
              msg4 or "未抛错")
        check("key_ctx on: token_ids 宽 8、L=6 → ValueError 含 'CARA key_ctx' 与 8/6",
              msg8 is not None and "CARA key_ctx" in msg8 and "8" in msg8 and "6" in msg8,
              msg8 or "未抛错")
        msg6, out6 = _try_ids(torch.randint(0, VOCAB, (2, 6)))
        check("key_ctx on: token_ids 宽 == L 正常输出有限",
              msg6 is None and out6 is not None and tuple(out6.shape) == (2, 6, 128)
              and bool(torch.isfinite(out6).all()))
        # 关 key_ctx：旧行为（宽 8 / L=6 取末 6 位，不报错）
        set_sw()
        torch.manual_seed(21)
        m_nok = build("param")
        m_nok.eval()
        with torch.no_grad():
            out_old, _ = m_nok.blocks[0].attn(x6, token_ids=torch.randint(0, VOCAB, (2, 8)))
        check("key_ctx off: token_ids 宽 8、L=6 仍按旧逻辑取末 6 位（正常）",
              tuple(out_old.shape) == (2, 6, 128) and bool(torch.isfinite(out_old).all()))
        # static + key_ctx on：不建 ctx、不报该 ValueError
        set_sw(key_ctx=True, rank=8, gamma=0.05)
        torch.manual_seed(21)
        m_st = build("static")
        m_st.eval()
        check("static + key_ctx on: 不建 ctx_A/ctx_B/ctx_gamma",
              all(not any(hasattr(b.attn, n) for n in ("ctx_A", "ctx_B", "ctx_gamma"))
                  for b in m_st.blocks))
        with torch.no_grad():
            out_st, _ = m_st.blocks[0].attn(x6, token_ids=torch.randint(0, VOCAB, (2, 8)))
        check("static + key_ctx on: 宽 8/L=6 不报该 ValueError（旧切片正常）",
              tuple(out_st.shape) == (2, 6, 128) and bool(torch.isfinite(out_st).all()))
        set_sw()

        # ================================================================
        # [4] relpos
        # ================================================================
        print("\n[4] relpos：可学相对位置查表")
        set_sw(relpos=True, rel_pos_max=16)
        torch.manual_seed(31)
        m_r = build("mix")
        m_r.eval()
        relp_params = sum(p.numel() for n, p in m_r.named_parameters() if n.endswith("cara_relpos"))
        check("relpos: nano 每层 (H,rel_max)=(4,16)，总参数量 N_layers·H·rel_max = 128",
              relp_params == n_layers * H * 16
              and all(tuple(b.attn.cara_relpos.shape) == (H, 16) for b in m_r.blocks),
              f"{relp_params}")
        m0, ratio = 0.30, 0.65
        hh = torch.arange(H, dtype=torch.float64)
        dd = torch.arange(16, dtype=torch.float64)
        exp_table = (-(m0 * (ratio ** hh))[:, None] * dd[None, :]).to(torch.float32)
        worst_t = max(float((b.attn.cara_relpos.detach() - exp_table).abs().max())
                      for b in m_r.blocks)
        check("relpos alibi init: table[h,d] == −0.30·0.65^h·d（误差<1e-5）",
              worst_t < 1e-5, f"max|Δ|={worst_t:.2e}")
        # float64 手算对拍注意力权重
        xa = torch.randn(2, 6, 128)
        ids6 = torch.tensor([[0, 1, 2, 3, 0, 1], [1, 2, 3, 0, 1, 0]])
        worst_w = 0.0
        for b in m_r.blocks:
            _, cap = _capture_attn(b.attn, xa, ids6)
            ref = _manual_weights_f64(b.attn, xa, ids6, "mix", m0, ratio).float()
            worst_w = max(worst_w, _mdf(cap, ref))
        check("relpos: 注意力权重 == float64 手算（无 relpos logits + −m_h·(i−j) + softmax）",
              worst_w < 1e-5, f"max|Δ|={worst_w:.2e}")
        # 与 ALiBi fixed 初值前向一致
        set_sw(alibi="fixed", m0=0.30, ratio=0.65)
        torch.manual_seed(31)
        m_fix = build("mix")
        m_fix.eval()
        miss, unexp = m_r.load_state_dict(m_fix.state_dict(), strict=False)
        check("relpos(alibi) vs alibi=fixed: 仅缺 cara_relpos（fixed 无非持久键）",
              set(miss) == {f"blocks.{i}.attn.cara_relpos" for i in range(n_layers)}
              and len(unexp) == 0)
        x_tok = torch.randint(0, VOCAB, (2, 10), generator=torch.Generator().manual_seed(5))
        with torch.no_grad():
            lg_r = m_r(x_tok)[0]
            lg_f = m_fix(x_tok)[0]
        check("relpos(alibi) 初值与 ATTN_CARA_ALIBI='fixed' 前向一致（max|Δ|<1e-5）",
              _mdf(lg_r, lg_f) < 1e-5, f"max|Δ|={_mdf(lg_r, lg_f):.2e}")
        # 因果性 + 未来权重精确 0
        with torch.no_grad():
            x_tok2 = x_tok.clone()
            x_tok2[:, -1] = (x_tok2[:, -1] + 1) % VOCAB
            lg_r2 = m_r(x_tok2)[0]
            _, cap12 = _capture_attn(m_r.blocks[0].attn, torch.randn(2, 12, 128),
                                     torch.randint(0, VOCAB, (2, 12)))
        fut = torch.triu(torch.ones(12, 12, dtype=torch.bool), diagonal=1)
        fut_max = max(float(cap12[:, h][..., fut].abs().max()) for h in range(H))
        check("relpos 因果性：改最后 token，前 L−1 位 logits 不变（<1e-6）",
              _mdf(lg_r[:, :-1], lg_r2[:, :-1]) < 1e-6)
        check("relpos: 未来位置权重精确为 0", fut_max == 0.0, f"max={fut_max:.2e}")
        # 梯度非零
        m_r.train()
        m_r.zero_grad(set_to_none=True)
        lg_rt = m_r(x_tok)[0]
        F.cross_entropy(lg_rt[:, :-1].reshape(-1, VOCAB),
                        x_tok[:, 1:].reshape(-1)).backward()
        gs = [b.attn.cara_relpos.grad for b in m_r.blocks]
        g_ok = all(g is not None and float(g.abs().sum()) > 0 for g in gs)
        check("relpos: 每层 cara_relpos 梯度非零", g_ok,
              f"min|g|sum={min(float(g.abs().sum()) for g in gs):.2e}" if g_ok else "grad=0/None")
        # zero-init 输出与 off 相同
        set_sw(relpos=True, rel_pos_max=16, relpos_init="zero")
        torch.manual_seed(31)
        m_rz = build("mix")
        m_rz.eval()
        set_sw()
        torch.manual_seed(31)
        m_off31 = build("mix")
        m_off31.eval()
        miss, unexp = m_rz.load_state_dict(m_off31.state_dict(), strict=False)
        with torch.no_grad():
            lg_rz = m_rz(x_tok)[0]
            lg_off31 = m_off31(x_tok)[0]
        check("relpos init 'zero': 输出与 off 相同（max|Δ|<1e-6）",
              _mdf(lg_rz, lg_off31) < 1e-6 and set(miss) == {f"blocks.{i}.attn.cara_relpos" for i in range(n_layers)},
              f"max|Δ|={_mdf(lg_rz, lg_off31):.2e}")
        # alibi fixed + relpos(zero) 叠加 == alibi fixed
        set_sw(alibi="fixed", m0=0.30, ratio=0.65, relpos=True, rel_pos_max=16, relpos_init="zero")
        torch.manual_seed(31)
        m_stack = build("mix")
        m_stack.eval()
        m_stack.load_state_dict(m_fix.state_dict(), strict=False)
        with torch.no_grad():
            lg_stack = m_stack(x_tok)[0]
        check("ALiBi fixed + relpos(zero) 叠加 == ALiBi fixed（max|Δ|<1e-6）",
              _mdf(lg_stack, lg_f) < 1e-6, f"max|Δ|={_mdf(lg_stack, lg_f):.2e}")
        # ALiBi fixed + relpos(alibi) 叠加 == 双倍偏置（各自效应之和）
        set_sw(alibi="fixed", m0=0.30, ratio=0.65, relpos=True, rel_pos_max=16, relpos_init="alibi")
        torch.manual_seed(31)
        m_dbl = build("mix")
        m_dbl.eval()
        m_dbl.load_state_dict(m_fix.state_dict(), strict=False)
        with torch.no_grad():
            _, cap_dbl = _capture_attn(m_dbl.blocks[0].attn, xa, ids6)
        # 显式重算双项参考：两个相同的 −m_h·(i−j) 偏置（ALiBi fixed 与 relpos alibi 各一份）
        hb, pfu = m_dbl.blocks[0].attn._cara_codes(ids6)
        B2, L2, d2 = xa.shape
        H2 = m_dbl.cfg.n_heads
        xd = xa.double()
        kh = hb.double() / 8.0
        kp = pfu.double()
        sel = (torch.arange(H2) < H2 // 2).view(1, H2, 1, 1)
        kk = torch.where(sel, kh.unsqueeze(1), kp.unsqueeze(1))
        qq = F.normalize(F.linear(xd, m_dbl.blocks[0].attn.wq.weight.double())
                         .view(B2, L2, H2, 64).transpose(1, 2), dim=-1, eps=1e-8)
        lgg = torch.matmul(qq, kk.transpose(-2, -1)) * m_dbl.blocks[0].attn.native_tau.double().view(1, H2, 1, 1)
        qi2 = torch.arange(L2).view(1, 1, L2, 1)
        ki2 = torch.arange(ids6.shape[1]).view(1, 1, 1, -1)
        mm = (m0 * (ratio ** torch.arange(H2, dtype=torch.float64))).view(1, H2, 1, 1)
        lgg = lgg - 2.0 * mm * (qi2 - ki2).double()
        lgg = lgg.masked_fill(ki2 > qi2, float("-inf"))
        ref_dbl = torch.nan_to_num(F.softmax(lgg, dim=-1), nan=0.0).float()
        check("ALiBi fixed + relpos(alibi) 叠加 == 两项之和（2× 偏置，max|Δ|<1e-5）",
              _mdf(cap_dbl, ref_dbl) < 1e-5, f"max|Δ|={_mdf(cap_dbl, ref_dbl):.2e}")

        # ================================================================
        # [5] vo：低秩 V/O 旁路
        # ================================================================
        print("\n[5] vo：低秩 V/O 旁路适配器")
        set_sw(vo_rank=-1)
        torch.manual_seed(41)
        raised_neg, msg_neg = False, ""
        try:
            build("mix")
        except ValueError as e:
            raised_neg, msg_neg = True, str(e)
        check("vo_rank < 0（-1）抛 ValueError", raised_neg and "VO_RANK" in msg_neg, msg_neg)
        set_sw(vo_rank=16)
        torch.manual_seed(41)
        m_v = build("mix")
        m_v.eval()
        a0 = m_v.blocks[0].attn
        check("vo16: 形状 Av(r,d)/Bv(H,D,r)/Ao(r,d)/Bo(d,r) 正确",
              tuple(a0.vo_Av.shape) == (16, 128)
              and tuple(a0.vo_Bv.shape) == (H, 32, 16)
              and tuple(a0.vo_Ao.shape) == (16, 128)
              and tuple(a0.vo_Bo.shape) == (128, 16))
        check("vo16: Bv/Bo 零初始化（Av/Ao 非零）",
              all(float(b.attn.vo_Bv.abs().max()) == 0.0 and float(b.attn.vo_Bo.abs().max()) == 0.0
                  and float(b.attn.vo_Av.abs().max()) > 0.0 and float(b.attn.vo_Ao.abs().max()) > 0.0
                  for b in m_v.blocks))
        n_vo = sum(p.numel() for n, p in m_v.named_parameters() if ".vo_" in n)
        check("vo16: nano 总参数量 = N_layers·(2·r·d + H·D·r + d·r) = 16,384",
              n_vo == n_layers * (2 * 16 * 128 + H * 32 * 16 + 128 * 16), f"{n_vo}")
        # 零初始化输出与 off 相同
        set_sw()
        torch.manual_seed(41)
        m_voff = build("mix")
        m_voff.eval()
        m_v.load_state_dict(m_voff.state_dict(), strict=False)
        x_v = torch.randint(0, VOCAB, (2, 16), generator=torch.Generator().manual_seed(6))
        with torch.no_grad():
            lg_v = m_v(x_v)[0]
            lg_vo = m_voff(x_v)[0]
            xa6 = torch.randn(2, 6, 128)
            o_v, _ = m_v.blocks[0].attn(xa6, token_ids=ids6)
            o_o, _ = m_voff.blocks[0].attn(xa6, token_ids=ids6)
        check("Bv/Bo 零初始化：整模型 logits 与 vo off 相同（<1e-6）",
              _mdf(lg_v, lg_vo) < 1e-6, f"max|Δ|={_mdf(lg_v, lg_vo):.2e}")
        check("Bv/Bo 零初始化：attn 输出与 vo off 相同（<1e-6）",
              _mdf(o_v, o_o) < 1e-6, f"max|Δ|={_mdf(o_v, o_o):.2e}")
        # 手算对拍：vo16 + gate0.1 + relpos(alibi)，Bv/Bo 设小随机非零
        set_sw(vo_rank=16, gate=0.1, relpos=True, rel_pos_max=16, relpos_init="alibi")
        torch.manual_seed(41)
        m_c = build("mix")
        m_c.eval()
        with torch.no_grad():
            for li, b in enumerate(m_c.blocks):
                gb1 = torch.Generator().manual_seed(7000 + li * 2)
                gb2 = torch.Generator().manual_seed(7001 + li * 2)
                b.attn.vo_Bv.copy_(torch.randn(b.attn.vo_Bv.shape, generator=gb1) * 0.05)
                b.attn.vo_Bo.copy_(torch.randn(b.attn.vo_Bo.shape, generator=gb2) * 0.05)
        worst_vo = 0.0
        for b in m_c.blocks:
            out_l, _ = b.attn(xa6, token_ids=ids6)
            ref_l = _manual_vo_out_f64(b.attn, xa6, ids6, "mix", 0.30, 0.65)
            worst_vo = max(worst_vo, _mdf(out_l, ref_l))
        check("vo 手算对拍（relpos alibi + gate.1 + V/O 适配器，按实现顺序，max|Δ|<1e-5）",
              worst_vo < 1e-5, f"max|Δ|={worst_vo:.2e}")
        # 因果性（Bv/Bo 非零 + relpos + gate）
        with torch.no_grad():
            x_v2 = x_v.clone()
            x_v2[:, -1] = (x_v2[:, -1] + 1) % VOCAB
            lg_c = m_c(x_v)[0]
            lg_c2 = m_c(x_v2)[0]
        check("vo 因果性：改最后 token，前 L−1 位 logits 不变（<1e-6）",
              _mdf(lg_c[:, :-1], lg_c2[:, :-1]) < 1e-6)
        # generate / kv_cache raise
        idx0 = torch.randint(0, VOCAB, (1, 4), generator=torch.Generator().manual_seed(8))
        out_gen = m_c.generate(idx0, max_new_tokens=5, temperature=1.0, top_k=10)
        check("vo: generate() 可跑，输出形状 (1,9) 且前缀保留",
              tuple(out_gen.shape) == (1, 9) and bool((out_gen[:, :4] == idx0).all())
              and bool(((out_gen >= 0) & (out_gen < VOCAB)).all()), str(tuple(out_gen.shape)))
        raised_kv, msg_kv = False, ""
        try:
            m_c.blocks[0].attn(xa6, kv_cache={"k": torch.zeros(1), "v": torch.zeros(1)},
                               token_ids=ids6)
        except RuntimeError as e:
            raised_kv, msg_kv = True, str(e)
        check("vo: 传 kv_cache 仍明确 raise RuntimeError", raised_kv and "KV cache" in msg_kv, msg_kv)
        # 梯度：首步 Bv/Bo 非零；Bv/Bo 设非零后 Av/Ao 非零
        set_sw(vo_rank=16)
        torch.manual_seed(42)
        m_g = build("mix")
        m_g.train()
        m_g.zero_grad(set_to_none=True)
        lg_g = m_g(x_v)[0]
        F.cross_entropy(lg_g[:, :-1].reshape(-1, VOCAB),
                        x_v[:, 1:].reshape(-1)).backward()
        gbv = [b.attn.vo_Bv.grad for b in m_g.blocks]
        gbo = [b.attn.vo_Bo.grad for b in m_g.blocks]
        b_ok = all(g is not None and float(g.abs().sum()) > 0 for g in gbv + gbo)
        check("vo 首步：每层 vo_Bv / vo_Bo 梯度非零", b_ok,
              f"min|g|sum={min(float(g.abs().sum()) for g in gbv + gbo):.2e}" if b_ok else "grad=0/None")
        with torch.no_grad():
            for li, b in enumerate(m_g.blocks):
                gb1 = torch.Generator().manual_seed(8000 + li * 2)
                gb2 = torch.Generator().manual_seed(8001 + li * 2)
                b.attn.vo_Bv.copy_(torch.randn(b.attn.vo_Bv.shape, generator=gb1) * 0.02)
                b.attn.vo_Bo.copy_(torch.randn(b.attn.vo_Bo.shape, generator=gb2) * 0.02)
        m_g.zero_grad(set_to_none=True)
        lg_g2 = m_g(x_v)[0]
        F.cross_entropy(lg_g2[:, :-1].reshape(-1, VOCAB),
                        x_v[:, 1:].reshape(-1)).backward()
        for nm in ("vo_Av", "vo_Ao", "vo_Bv", "vo_Bo"):
            gs = [getattr(b.attn, nm).grad for b in m_g.blocks]
            ok = all(g is not None and float(g.abs().sum()) > 0 for g in gs)
            check(f"vo Bv/Bo 设非零后：每层 {nm}.grad 非零", ok,
                  f"min|g|sum={min(float(g.abs().sum()) for g in gs):.2e}" if ok else "grad=0/None")

        # ================================================================
        # [6] base preset 参数量实测
        # ================================================================
        print("\n[6] base preset 参数实测（vocab=32000, d=512, H=8, L=8, ffn=code k=8 r=32）")
        A.ATTN_NATIVE = "CARA"
        A.ATTN_CARA_KEYS = "param"
        A.ATTN_NATIVE_TEMP = 4.0

        def build_base():
            torch.manual_seed(0)
            return A.build_transformer(vocab_size=32000, n_words=32000, preset="base",
                                       max_len=256, ffn_mode="code", k_basis=8, rank=32)

        cases = [
            ("param", dict(), 34_185_792),
            ("param+relpos", dict(relpos=True), 34_202_176),
            ("param+vo16", dict(vo_rank=16), 34_447_936),
            ("param+gate.1", dict(gate=0.1), 34_185_856),
            ("param+relpos+vo16+gate.1",
             dict(relpos=True, vo_rank=16, gate=0.1), 34_464_384),
        ]
        got = {}
        for tag, cfg, exp_n in cases:
            set_sw(**cfg)
            m = build_base()
            got[tag] = sum(p.numel() for p in m.parameters())
            del m
            gc.collect()
            check(f"base {tag}: {got[tag]:,} == {exp_n:,}", got[tag] == exp_n,
                  f"实测 {got[tag]:,}")
        inc_rp = got["param+relpos"] - got["param"]
        inc_vo = got["param+vo16"] - got["param"]
        inc_g = got["param+gate.1"] - got["param"]
        inc_all = got["param+relpos+vo16+gate.1"] - got["param"]
        check("base 增量分解 == relpos 16,384 + vo16 262,144 + gate 64 = 278,592",
              (inc_rp, inc_vo, inc_g, inc_all) == (16_384, 262_144, 64, 278_592),
              f"relpos+{inc_rp}, vo+{inc_vo}, gate+{inc_g}, all+{inc_all}")
    finally:
        for k, v in _DEFAULTS.items():
            setattr(A, k, v)
        for k in ("ATTN_NATIVE", "ATTN_CARA_KEYS", "ATTN_NATIVE_TEMP", "ATTN_NATIVE_TOPK"):
            setattr(A, k, _SAVED[k])

    # ================================================================
    # [7] 恢复
    # ================================================================
    print("\n[7] 全局开关恢复默认")
    restored = all(getattr(A, k) == v for k, v in _DEFAULTS.items())
    check("[7] v2+v3 全局全部恢复默认（含 RELPOS=False/256/'alibi'/VO_RANK=0）", restored,
          f"alibi={A.ATTN_CARA_ALIBI!r}, gate={A.ATTN_CARA_GATE!r}, "
          f"key_ctx={A.ATTN_CARA_KEY_CTX!r}, relpos={A.ATTN_CARA_RELPOS!r}/"
          f"{A.ATTN_CARA_RELPOS_MAX!r}/{A.ATTN_CARA_RELPOS_INIT!r}, "
          f"vo_rank={A.ATTN_CARA_VO_RANK!r}")
    check("[7] 其它全局恢复：ATTN_NATIVE='none', CARA_KEYS='mix', TEMP=4.0",
          A.ATTN_NATIVE == "none" and A.ATTN_CARA_KEYS == "mix" and A.ATTN_NATIVE_TEMP == 4.0)

    print()
    if failures:
        print(f"  [FAIL] CARA v3 自检 {len(failures)} 项失败：")
        for f in failures:
            print(f"    - {f}")
        raise SystemExit(1)
    print(f"  [PASS] CARA v3 自检全部通过（{passed} 项）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
