# -*- coding: utf-8 -*-
"""
因果自注意力 —— Cabinet-BNN 从「固定长度池化」升级为真正的序列模型。

为什么这一步是必须的（此前全流程的疏漏）：
    之前的 BNNWordLM 只是把字符嵌入做均值池化，再接两个线性层，上下文固定 7 字符、
    无 token 间信息交互。那不是 Transformer，无法承载任何对话能力。
    注意力是 LLM 能规模化的根本机制，必须先把它补上。

设计取舍（重要）：
    注意力需要 Q/K/V/O 投影在所有 token 间共享 ——
    否则 Q 与 K 不在同一空间，内积无定义。
    因此本模块【使用全局权重】。这与「无全局权重，参数 per-token」的设计冲突，
    冲突的定量后果见 docs/：真实词表下 per-token 注意力投影需 ~49 GB 权重存储。

    折中方案（本实现采用）：
      · 注意力投影 = 全局权重（这是注意力的语义要求）
      · per-token 权重码作用于【输出侧】，即注意力之后的通道调制
    这样既保留注意力的正确语义，又保留权重码的热更改能力。

三种模式（attention_mode）：
    "global"  标准全局注意力（默认，推荐）
    "code"    注意力投影也用权重码生成（仅小词表可行性验证用，会爆内存）
    "hybrid"  全局投影 + per-token 通道调制（兼顾两者）
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import WeightCodeTable, binary_activation


# ---- D 探针（2026-12-24）：注意力 + 关系码距偏置 ----
# "none"    : 标准注意力（不创建 rel_bias 参数；模型/状态字典与旧版完全一致）
# "cos"     : b_ij = β_h · cos( param_shadow[x_i], param_shadow[x_j] )          （浮点关系码）
# "hamming" : b_ij = β_h · ( sign(p_i)·sign(p_j) / P )——±1 码的 −Hamming 等价（STE 直通）
# 每层每个头一个可学习标量 β（初始 REL_BIAS_INIT）；偏置加在 softmax 之前。
REL_BIAS_KIND = "none"
REL_BIAS_INIT = 0.1

# ---- A 方案（2026-12-24）：码生成注意力投影 ----
# ATTN_CODE_ON = False : 标准全局 wq/wk/wv/wo（旧行为）
# True : q/k/v/o 四个投影都由该 token 的码生成：W_*(t)=Σ_j s_j(t)·U*_j V*_jᵀ
#        （低秩 r=ATTN_CODE_RANK，与 FFN 同一套 s = mask(hash)·p）
ATTN_CODE_ON = False
ATTN_CODE_RANK = 32

# ---- B / C 方案（2026-12-24）：纯码距注意力 / 关系码稀疏邻居（无全局 Q/K/V/O 投影）----
# "none" : 关闭
# "B"    : 纯码距注意力 —— 头 0..H/2−1：hash 位码 16-bit 片段 ±1 点积 / 片段长；
#          头 H/2..H−1：param 16 维片段余弦；logits = τ_h · sim；value = 隐状态按头切片（无 Wv/Wo）
# "C"    : 同 B 的打分，但先用「全 64 维 param 余弦」做因果 top-k 邻居图（ATTN_NATIVE_TOPK），
#          只在邻居内 softmax（关系码稀疏邻居 / 关系图）
# "CARA" : 码寻址检索注意力（Code-Addressed Retrieval Attention）——
#          查询/键都在码空间（hash 位码 ±1 向量 / param 关系码单位方向）做余弦检索，
#          每头可学温度 τ 初始 = ATTN_NATIVE_TEMP；无 W_K/W_V/W_O，value = 隐状态头切片。
#          头分配与是否带 W_Q 由 ATTN_CARA_KEYS 决定（"mix" | "hash" | "param" | "static"）。
ATTN_NATIVE = "none"
ATTN_NATIVE_TOPK = 16
ATTN_NATIVE_TEMP = 4.0
# CARA 键/查询头类型："mix"/"static" 前 H//2 头 = hash 头、其余 = param 头；
# "hash" 全部 hash 头；"param" 全部 param 头。
# "static" 不创建 wq：查询直接用 token 自身码方向（零查询参数）；其余模式由 wq(x) 投影。
# 注意：编码边界 s = 2b − 1（bit 1 → +1，bit 0 → −1），⟨s,t⟩ = 64 − 2·d_H；
#       不要把 {0,1} 原始位与 {−1,+1} 混在同一内积里。
ATTN_CARA_KEYS = "mix"

# ---- CARA v2（2026-12-24）：三个相互独立、默认关闭的开关 ----
# 全关时：不建任何新参数/缓冲区，行为与 state_dict 与旧 CARA 完全一致（旧 ckpt 可载）。
# 1) ALiBi 式位置 / 近因偏置（只在 _cara_forward 的 softmax 之前）：
#      logits_h(i,j) += slope_h · (ki − qi) = slope_h · (j − i)   （j ≤ i 时为负距离）
#    "fixed"   : slope_h = m0·ratio^h，无参数（非持久 buffer，不写进 state_dict）
#    "learned" : self.cara_alibi_raw (H,)，slope_h = softplus(raw_h)，
#                初值 raw_h = log(expm1(m0·ratio^h)) 使初值等于 fixed 的 m_h
#    "off"     : 不建参数、不加项
ATTN_CARA_ALIBI = "off"
ATTN_CARA_ALIBI_M0 = 0.30
ATTN_CARA_ALIBI_RATIO = 0.65
# 2) 每头标量输出门控：out_h = (att @ v)_h · cara_gate_h；
#    仅当 ATTN_NATIVE=="CARA" 且 ATTN_CARA_GATE > 0 时建 self.cara_gate (H,)，
#    初值 = ATTN_CARA_GATE；<= 0（默认 0.0）不建参数、不乘。static 模式同样支持。
ATTN_CARA_GATE = 0.0
# 3) 低秩上下文键残差（仅 CARA 且 keys != "static" 且 KEY_CTX=True 时建参数）：
#      k ← normalize(k + ctx_gamma_h · (x @ ctx_Aᵀ) @ ctx_B_h)
#    避开 nn.Linear（BNNTransformerLM._init_weights 会把它重置成 N(0,0.02)）。
ATTN_CARA_KEY_CTX = False
ATTN_CARA_KEY_RANK = 8
ATTN_CARA_KEY_GAMMA = 0.05

# ---- CARA v3（2026-12-24 第二轮）：两个新开关（默认关闭）----
# 1) 可学相对位置查表：每层建 self.cara_relpos (n_heads, rel_max)；
#    logits_h(i,j) += table[h, clamp(i−j, 0, rel_max−1)]，在因果 mask 前。
#    init "alibi": table[h,d] = −(m0·ratio^h)·d（m0/ratio 复用 ATTN_CARA_ALIBI_M0/RATIO）；
#    init "zero" : 全零。与 ATTN_CARA_ALIBI 同时开时两项叠加。
ATTN_CARA_RELPOS = False
ATTN_CARA_RELPOS_MAX = 256
ATTN_CARA_RELPOS_INIT = "alibi"
# 2) 低秩 V/O 旁路适配器：rank r>0 时每层建
#    vo_Av (r,d) / vo_Bv (H,D,r) 零初始化 / vo_Ao (r,d) / vo_Bo (d,r) 零初始化；
#    0 = off；r<0 抛 ValueError。Bv/Bo 零初始化 → 初始输出严格等于旧 CARA。
ATTN_CARA_VO_RANK = 0

# 新参数初始化用局部 CPU Generator（固定种子 + 层号 + 用途偏移），
# 不消耗 PyTorch 全局 RNG；因此同 seed 下开关 on/off 不影响其它权重初值。
_CARA_INIT_SEED = 20261224
_CARA_INIT_STRIDE = 1009
_CARA_KIND_CTX_A = 1
_CARA_KIND_CTX_B = 2
_CARA_KIND_VO_AV = 3
_CARA_KIND_VO_AO = 4


def _cara_local_rng(layer_idx: int, kind: int) -> torch.Generator:
    """局部 CPU Generator：跨进程确定、各层不同、不碰全局 RNG。"""
    g = torch.Generator(device="cpu")
    g.manual_seed(_CARA_INIT_SEED + int(layer_idx) * _CARA_INIT_STRIDE + int(kind))
    return g


# =====================================================================
# 因果自注意力
# =====================================================================

class CodeGenProj(nn.Module):
    """A 方案：per-token 码生成线性投影（低秩；无激活、无 scale）。

    y_i = W(x_i)·x_i,  W(t) = Σ_j s_j(t)·U_j V_jᵀ.
    x: (M, d_in)，ids: (M,) → (M, d_out)。
    """

    def __init__(self, d_in: int, d_out: int, code_table: WeightCodeTable, rank: int = 32):
        super().__init__()
        self.code_table = code_table
        self.d_in, self.d_out, self.rank = d_in, d_out, rank
        k = code_table.cfg.k_basis
        b = (1.0 / max(d_in, 1)) ** 0.5
        self.U = nn.Parameter(torch.randn(k, rank, d_out) * b)
        self.V = nn.Parameter(torch.randn(k, rank, d_in) * b)

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        s = self.code_table.sign_patterns()[ids]          # (M, k)
        a = torch.einsum("md,krd->mkr", x, self.V)         # (M, k, r)
        a = a * s.unsqueeze(-1)
        return torch.einsum("mkr,kro->mo", a, self.U)      # (M, d_out)

class CausalSelfAttention(nn.Module):
    """多头因果自注意力，支持 KV Cache，可选【双向关系门】。

    实现要点：
      · 因果掩码用 -inf 加在 softmax 之前（不是乘 0），否则梯度路径不对
      · 缩放因子 1/sqrt(head_dim)，不是 1/sqrt(d_model)
      · RoPE 位置编码（可选），比可学习位置嵌入更利于长度外推
      · KV cache 增量拼接，避免每步重算整段

    双向关系门（relation_gate=True）：
        标准注意力里 token i 对 j 的关注只由 (q_i·k_j) 决定，是「内容相似度」。
        本机制额外引入一个【关系分数】，由两个 token 各自的「关系向量」内积给出：

            att_ij = softmax_j( (q_i·k_j)/sqrt(D) · g_ij )
            g_ij   = 1 + gamma * <u_i, u_j> / sqrt(r)

        设计要点：
          · g 是【对称】的（<u_i,u_j> = <u_j,u_i>）—— 关系本身双向，
            但信息流仍由因果掩码控制，两者正交。
          · gamma 初始为 0 -> 起点严格等于原始注意力。这样从已训练权重出发
            微调时不会因随机初始化而破坏原有能力（踩过随机初始化把
            val_loss 从 3.12 打到 6.00 的坑）。
          · 门作用在 softmax 【内部】：g < 1 压低不相关 token 的注意力权重，
            g -> 0 相当于软屏蔽。这比加在 softmax 之后更有结构约束力。

        注意：关系分数由 token 身份决定，与隐状态无关 ->
        可预计算、所有层所有头共享，代价为 O(B·L²·r)。
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0,
                 use_rope: bool = True, max_len: int = 512,
                 relation_gate: bool = False, n_relation: int = 0,
                 relation_dim: int = 16, relation_heads: int = 1,
                 code_table: WeightCodeTable | None = None,
                 layer_idx: int = 0):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model({d_model}) 必须能被 n_heads({n_heads}) 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.max_len = max_len

        # 全局权重（标准） 或 码生成投影（A 方案）
        if code_table is not None:
            object.__setattr__(self, "_code_table_ref", code_table)
        if ATTN_NATIVE != "none":
            assert code_table is not None, "ATTN_NATIVE 需要 code_table"
            self.native_tau = nn.Parameter(torch.full((n_heads,), float(ATTN_NATIVE_TEMP)))
            # 注意：B/C 没有全局 wq/wk/wv/wo；value 用隐状态按头切片
            if ATTN_NATIVE == "CARA":
                if ATTN_CARA_KEYS not in ("mix", "hash", "param", "static"):
                    raise ValueError(f"未知 ATTN_CARA_KEYS: {ATTN_CARA_KEYS}")
                _vo_rank = int(ATTN_CARA_VO_RANK)
                if _vo_rank < 0:
                    raise ValueError(f"ATTN_CARA_VO_RANK 必须 >= 0，收到 {_vo_rank}")
                if ATTN_CARA_KEYS != "static":
                    # CARA 唯一新增注意力参数：每头 64 维码空间的查询投影。
                    # base/tiny/small 下 d_model == n_heads*64，等价 nn.Linear(d_model, d_model)
                    # （base: 512×512）。nano 的 head_dim=32≠64，按「每头 64 列」输出 n_heads*64，
                    # 否则 32 维查询无法与 64 维码键做内积。
                    self.wq = nn.Linear(d_model, n_heads * 64, bias=False)
                # ---- CARA v2 开关（默认全关 → 不建任何参数/缓冲区，state_dict 不变）----
                if ATTN_CARA_ALIBI not in ("off", "fixed", "learned"):
                    raise ValueError(f"未知 ATTN_CARA_ALIBI: {ATTN_CARA_ALIBI}")
                if ATTN_CARA_ALIBI != "off":
                    m0 = float(ATTN_CARA_ALIBI_M0)
                    ratio = float(ATTN_CARA_ALIBI_RATIO)
                    # 用 float64 算初值再落 float32，保证 softplus(raw) 与 fixed 斜率误差极小
                    m_init = m0 * (ratio ** torch.arange(n_heads, dtype=torch.float64))
                    if ATTN_CARA_ALIBI == "fixed":
                        # 非持久 buffer：不写进 state_dict，但随 .to(device) 迁移
                        self.register_buffer("cara_alibi_slopes",
                                             m_init.to(torch.float32), persistent=False)
                    else:
                        # raw_h = log(expm1(m_h))  =>  softplus(raw_h) == m_h。
                        # m0=0（或负）时 expm1(0)=0 → log(0)=-inf；截到极小正数保证有限。
                        m_pos = m_init.clamp_min(1e-8)
                        raw = torch.log(torch.expm1(m_pos)).to(torch.float32)
                        self.cara_alibi_raw = nn.Parameter(raw)
                if float(ATTN_CARA_GATE) > 0:
                    # 每头标量输出门控（static 也支持）
                    self.cara_gate = nn.Parameter(
                        torch.full((n_heads,), float(ATTN_CARA_GATE)))
                if ATTN_CARA_KEY_CTX:
                    if ATTN_CARA_KEYS == "static":
                        # static 无 W_K（键 = token 自身码方向）：忽略不建；
                        # 提示在 BNNTransformerLM.__init__ 与 08_train_lm 的 [CARA] 行里给出。
                        pass
                    else:
                        rank = int(ATTN_CARA_KEY_RANK)
                        if rank < 1:
                            raise ValueError(f"ATTN_CARA_KEY_RANK 必须 >= 1，收到 {rank}")
                        # 不用 nn.Linear：_init_weights 会把 Linear 重置为 N(0,0.02)。
                        # ctx_A (rank,d) → z = x @ Aᵀ 每维 std≈1；
                        # ctx_B (H,rank,64) → 每头把 rank 维映射到 64 维码/查询空间。
                        # 用局部 Generator：不消耗全局 RNG，各层/各用途流不同且确定。
                        g_a = _cara_local_rng(layer_idx, _CARA_KIND_CTX_A)
                        g_b = _cara_local_rng(layer_idx, _CARA_KIND_CTX_B)
                        self.ctx_A = nn.Parameter(
                            torch.randn(rank, d_model, generator=g_a, device="cpu")
                            / math.sqrt(d_model))
                        self.ctx_B = nn.Parameter(
                            torch.randn(n_heads, rank, 64, generator=g_b, device="cpu")
                            / math.sqrt(rank))
                        self.ctx_gamma = nn.Parameter(
                            torch.full((n_heads,), float(ATTN_CARA_KEY_GAMMA)))
                # ---- CARA v3：可学相对位置查表 ----
                if ATTN_CARA_RELPOS:
                    if ATTN_CARA_RELPOS_INIT not in ("alibi", "zero"):
                        raise ValueError(
                            f"未知 ATTN_CARA_RELPOS_INIT: {ATTN_CARA_RELPOS_INIT}")
                    rel_max = int(ATTN_CARA_RELPOS_MAX)
                    if rel_max < 1:
                        raise ValueError(f"ATTN_CARA_RELPOS_MAX 必须 >= 1，收到 {rel_max}")
                    if ATTN_CARA_RELPOS_INIT == "alibi":
                        m0 = float(ATTN_CARA_ALIBI_M0)
                        ratio = float(ATTN_CARA_ALIBI_RATIO)
                        slopes = m0 * (ratio ** torch.arange(n_heads, dtype=torch.float64))
                        dists = torch.arange(rel_max, dtype=torch.float64)
                        table = -(slopes[:, None] * dists[None, :])
                        self.cara_relpos = nn.Parameter(table.to(torch.float32))
                    else:
                        self.cara_relpos = nn.Parameter(torch.zeros(n_heads, rel_max))
                # ---- CARA v3：低秩 V/O 旁路适配器 ----
                if _vo_rank > 0:
                    g_av = _cara_local_rng(layer_idx, _CARA_KIND_VO_AV)
                    g_ao = _cara_local_rng(layer_idx, _CARA_KIND_VO_AO)
                    self.vo_Av = nn.Parameter(
                        torch.randn(_vo_rank, d_model, generator=g_av, device="cpu")
                        / math.sqrt(d_model))
                    self.vo_Bv = nn.Parameter(
                        torch.zeros(n_heads, self.head_dim, _vo_rank))
                    self.vo_Ao = nn.Parameter(
                        torch.randn(_vo_rank, d_model, generator=g_ao, device="cpu")
                        / math.sqrt(d_model))
                    self.vo_Bo = nn.Parameter(torch.zeros(d_model, _vo_rank))
        elif ATTN_CODE_ON:
            assert code_table is not None, "ATTN_CODE_ON 需要 code_table"
            rk = int(ATTN_CODE_RANK)
            self.cq = CodeGenProj(d_model, d_model, code_table, rk)
            self.ck = CodeGenProj(d_model, d_model, code_table, rk)
            self.cv = CodeGenProj(d_model, d_model, code_table, rk)
            self.co = CodeGenProj(d_model, d_model, code_table, rk)
        else:
            self.wq = nn.Linear(d_model, d_model, bias=False)
            self.wk = nn.Linear(d_model, d_model, bias=False)
            self.wv = nn.Linear(d_model, d_model, bias=False)
            self.wo = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        # ---- D 探针：关系码距偏置（只读引用 code_table，不注册为子模块，避免重复 state_dict 键）----
        if REL_BIAS_KIND != "none":
            assert code_table is not None, "REL_BIAS_KIND!=none 需要传入 code_table"
            self.rel_bias = nn.Parameter(torch.full((n_heads,), float(REL_BIAS_INIT)))
            object.__setattr__(self, "_code_table_ref", code_table)

        # ---- 双向关系门 ----
        self.relation_gate = relation_gate
        self.relation_heads = relation_heads if relation_gate else 0
        if relation_gate:
            assert n_relation > 0, "relation_gate=True 需要 n_relation（词表大小）"
            self.n_relation = n_relation
            self.relation_dim = relation_dim
            # u_t: 每个 token 一个关系向量（= 设计中的「信息码承载关系」）
            self.rel_embed = nn.Embedding(n_relation, relation_dim)
            # 初始化量级很重要（踩过坑）：
            #   关系分数 s = <u_i,u_j>/sqrt(r)。若 u ~ N(0, σ²)，则
            #   std(s) ≈ σ²·sqrt(r)/sqrt(r) = σ²。
            #   σ=0.02 时 std(s)=4e-4，门只变化 ±0.0007，而注意力 logits 的
            #   std 约 0.33 —— 门的扰动小三四个数量级，等于没施加。
            #   取 σ = 1/sqrt(r) 使 std(s) ≈ 1/r·... 实测 std(s)≈O(0.1~1)，
            #   门的变化与 logits 同量级，才真正起作用。
            nn.init.normal_(self.rel_embed.weight, std=1.0 / math.sqrt(relation_dim))
            # gamma 初始为 0 -> g 恒等于 1 -> 严格退化为原始注意力
            self.rel_gamma = nn.Parameter(torch.zeros(relation_heads))
            self.relation_hidden = relation_dim // max(relation_heads, 1)

        if use_rope:
            # 预计算 RoPE 的 cos/sin 表
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float()
                                          / self.head_dim))
            t = torch.arange(max_len).float()
            freqs = torch.outer(t, inv_freq)                    # (L, head_dim/2)
            emb = torch.cat([freqs, freqs], dim=-1)             # (L, head_dim)
            self.register_buffer("rope_cos", emb.cos(), persistent=False)
            self.register_buffer("rope_sin", emb.sin(), persistent=False)

    def _apply_rope(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """对 (B, H, L, D) 施加旋转位置编码。"""
        L = x.shape[-2]
        cos = self.rope_cos[offset : offset + L].to(x.dtype)     # (L, D)
        sin = self.rope_sin[offset : offset + L].to(x.dtype)
        # 相邻两维配对旋转
        x1, x2 = x[..., 0::2], x[..., 1::2]
        rx1 = x1 * cos[..., 0::2] - x2 * sin[..., 0::2]
        rx2 = x1 * sin[..., 0::2] + x2 * cos[..., 0::2]
        out = torch.stack([rx1, rx2], dim=-1).flatten(-2)
        return out

    def _relation_gate(self, token_ids: torch.Tensor) -> torch.Tensor | None:
        """计算关系门 g，(B, Hr, L, L)。

        对称矩阵；gamma=0 时恒为 1（由调用方短路，避免无谓计算）。
        """
        if not self.relation_gate or token_ids is None:
            return None
        B, L = token_ids.shape
        u = self.rel_embed(token_ids)                            # (B, L, r)
        # 内积矩阵（对称）
        s = torch.matmul(u, u.transpose(-2, -1))                 # (B, L, L)
        # 按 head 分组（relation_heads=1 时退化为标量门）
        Hr = self.relation_heads
        if Hr > 1:
            d = self.relation_hidden
            s = s.view(B, L, L, Hr, d).sum(-1).transpose(1, 3)   # (B, Hr, L, L)
        else:
            s = s.unsqueeze(1)                                   # (B, 1, L, L)
        s = s / math.sqrt(max(self.relation_dim, 1))
        g = 1.0 + self.rel_gamma.view(1, Hr, 1, 1) * s
        return g

    def _code_rel_sim(self, token_ids: torch.Tensor) -> torch.Tensor:
        """(B, Lk, Lk) 关系码（param 段）相似度矩阵。"""
        p = self._code_table_ref.param_shadow
        if REL_BIAS_KIND == "hamming":
            s = torch.sign(p)
            s = p + (s - p).detach()                 # STE：前向 ±1
            e = s[token_ids]                         # (B, Lk, P)
            return torch.matmul(e, e.transpose(-2, -1)) / p.shape[1]
        pn = F.normalize(p.float(), dim=-1)          # 逐 token 的余弦相似度
        e = pn[token_ids]
        return torch.matmul(e, e.transpose(-2, -1))

    def _native_sims(self, ids_q: torch.Tensor, ids_k: torch.Tensor) -> torch.Tensor:
        """B/C：按头切码位段的相似度 (B, H, L, Lk)。前半头=hash 位码片段；后半头=param 片段余弦。"""
        tab = self._code_table_ref
        H = self.n_heads
        hs = max(1, H // 2)
        widths = [64 // hs + (1 if i < 64 % hs else 0) for i in range(hs)]
        hc = tab.hash_code
        shifts = torch.arange(64, device=hc.device)
        hb = (((hc.unsqueeze(1) >> shifts) & 1).float() * 2.0 - 1.0)      # (N,64)
        pf = tab.param_shadow.float()                                     # (N,64)
        sims = []
        off = 0
        for w in widths:
            sl = slice(off, off + w); off += w
            bq = hb[ids_q][..., sl]; bk = hb[ids_k][..., sl]
            sims.append(torch.matmul(bq, bk.transpose(-2, -1)) / w)
        off = 0
        for w in widths:
            sl = slice(off, off + w); off += w
            pq = F.normalize(pf[ids_q][..., sl], dim=-1, eps=1e-8)
            pk = F.normalize(pf[ids_k][..., sl], dim=-1, eps=1e-8)
            sims.append(torch.matmul(pq, pk.transpose(-2, -1)))
        return torch.stack(sims, dim=1).float()                           # (B,H,L,Lk)

    def _native_forward(self, x: torch.Tensor, token_ids: torch.Tensor | None,
                        kv_cache: dict | None):
        """B/C 前向：无 Q/K 投影；value = 隐状态按头切片，无 W_o。"""
        if kv_cache is not None:
            raise RuntimeError("ATTN_NATIVE(B/C) 暂不支持 KV cache")
        assert token_ids is not None, "ATTN_NATIVE 需要 token_ids"
        B, L, d = x.shape
        H, D = self.n_heads, self.head_dim
        ids_q = token_ids[:, -L:] if token_ids.shape[1] != L else token_ids
        ids_k = token_ids
        Lk = ids_k.shape[1]
        sims = self._native_sims(ids_q, ids_k)                            # (B,H,L,Lk)
        logits = sims * self.native_tau.view(1, H, 1, 1)
        qi = torch.arange(L, device=x.device).unsqueeze(1)
        ki = torch.arange(Lk, device=x.device).unsqueeze(0)
        future = ki > qi                                                  # (L,Lk)
        if ATTN_NATIVE == "C":
            pf = F.normalize(self._code_table_ref.param_shadow.float(), dim=-1, eps=1e-8)
            sim_full = torch.matmul(pf[ids_q], pf[ids_k].transpose(-2, -1))   # (B,L,Lk)
            sim_m = sim_full.masked_fill(future.unsqueeze(0), float("-inf"))
            kk = min(int(ATTN_NATIVE_TOPK), Lk)
            _, idx = torch.topk(sim_m, k=kk, dim=-1)
            allow = torch.zeros_like(sim_full, dtype=torch.bool).scatter_(-1, idx, True)
            allow = allow & (~future).unsqueeze(0)
            logits = logits.masked_fill(~allow.unsqueeze(1), float("-inf"))
        logits = logits.masked_fill(future.unsqueeze(0).unsqueeze(0), float("-inf"))
        att = F.softmax(logits, dim=-1)
        att = torch.nan_to_num(att, nan=0.0)
        att = self.dropout(att)
        v = x.view(B, L, H, D).transpose(1, 2)                            # (B,H,L,D)
        out = (att @ v).transpose(1, 2).reshape(B, L, d)
        return out, None

    # ---- CARA：码寻址检索注意力（Code-Addressed Retrieval Attention）----
    def _cara_codes(self, ids: torch.Tensor):
        """返回 (hb, pfu)，形状 (..., 64)。

        hb  : hash 位码低 64 位做 {0,1} → {−1,+1} 编码 s = 2b − 1 后按 ids 索引；
              因此 ⟨s_a, s_b⟩ = 64 − 2·d_H（d_H 为低 64 位汉明距离）。
        pfu : param_shadow.float() 逐 token L2 归一化后的单位关系码方向，按 ids 索引。
        ids 可为 (B, L) 或 (M,)。
        """
        tab = self._code_table_ref
        hc = tab.hash_code                                    # int64，(N,)
        shifts = torch.arange(64, device=hc.device)
        hb = (((hc.unsqueeze(1) >> shifts.unsqueeze(0)) & 1).float() * 2.0 - 1.0)
        hb = hb[ids]                                          # (...,64) ∈ {−1,+1}
        pfu = F.normalize(tab.param_shadow.float(), dim=-1, eps=1e-8)
        pfu = pfu[ids]                                        # (...,64) 单位方向
        return hb, pfu

    def _cara_forward(self, x: torch.Tensor, token_ids: torch.Tensor | None,
                      kv_cache: dict | None):
        """CARA 前向：查询/键均为单位方向，cos = ⟨q, k⟩，logits = τ_h · cos。

        value 仍为隐状态按头切片，无 W_V/W_O；暂不支持 KV cache。
        """
        if kv_cache is not None:
            raise RuntimeError("ATTN_NATIVE(CARA) 暂不支持 KV cache")
        assert token_ids is not None, "ATTN_NATIVE(CARA) 需要 token_ids"
        B, L, d = x.shape
        H = self.n_heads
        D = self.head_dim
        # key_ctx 启用时 token_ids 长度必须精确等于查询位置数 L（不可先切末 L 位）；
        # 关 key_ctx 时保留旧行为（长于 L 取末 L 位）。static 无 ctx_A 不触发。
        if (getattr(self, "ctx_A", None) is not None
                and token_ids.shape[1] != L):
            raise ValueError(
                f"CARA key_ctx 要求 token_ids 长度 == 查询位置数 L，"
                f"收到 token_ids 长度 {token_ids.shape[1]} 与 L {L}")
        ids = token_ids[:, -L:] if token_ids.shape[1] != L else token_ids
        Lk = ids.shape[1]
        mode = ATTN_CARA_KEYS
        if mode == "hash":
            head_is_hash = torch.ones(H, dtype=torch.bool, device=x.device)
        elif mode == "param":
            head_is_hash = torch.zeros(H, dtype=torch.bool, device=x.device)
        else:                                                 # "mix" / "static"
            hs = H // 2
            head_is_hash = torch.arange(H, device=x.device) < hs
        hb, pfu = self._cara_codes(ids)                       # (B,Lk,64)
        hb = hb.to(x.dtype)
        pfu = pfu.to(x.dtype)
        k_hash = F.normalize(hb, dim=-1, eps=1e-8)            # ±1 向量 / 8（已单位化）
        k_param = pfu                                         # 单位方向
        sel = head_is_hash.view(1, H, 1, 1)
        k = torch.where(sel, k_hash.unsqueeze(1), k_param.unsqueeze(1))   # (B,H,Lk,64)
        # ---- CARA v2：低秩上下文键残差（仅非 static 时构造了 ctx_*；static 忽略）----
        if getattr(self, "ctx_A", None) is not None:
            rank = self.ctx_A.shape[0]
            z = torch.matmul(x.reshape(-1, d), self.ctx_A.t()).view(B, L, rank)
            # ctx_B 形状 (H,rank,64)：z(B,L,rank) @ B_h(rank,64) → 每头 (B,L,64)
            ctx = torch.matmul(z.unsqueeze(1), self.ctx_B)     # (B,H,L,64)
            ctx = ctx.to(k.dtype) * self.ctx_gamma.view(1, H, 1, 1).to(k.dtype)
            k = F.normalize(k + ctx, dim=-1, eps=1e-8)
        if mode == "static":
            # 零查询参数：hash 头查询 = 本 token 的 hash 方向；param 头 = 本 token 的 param 方向
            q = torch.where(sel, k_hash.unsqueeze(1), k_param.unsqueeze(1))
        else:
            q = self.wq(x).view(B, L, H, 64).transpose(1, 2)  # (B,H,L,64)
            q = F.normalize(q, dim=-1, eps=1e-8)
        cos = torch.matmul(q, k.transpose(-2, -1))            # (B,H,L,Lk)
        logits = cos * self.native_tau.view(1, H, 1, 1)
        qi = torch.arange(L, device=x.device).unsqueeze(1)
        ki = torch.arange(Lk, device=x.device).unsqueeze(0)
        # ---- CARA v2：ALiBi 式近因偏置（softmax 前；ki−qi = j−i ≤ 0 对 j≤i）----
        alibi_raw = getattr(self, "cara_alibi_raw", None)
        if alibi_raw is not None:
            slopes = F.softplus(alibi_raw).to(logits.dtype)
        else:
            slopes = getattr(self, "cara_alibi_slopes", None)
            if slopes is not None:
                slopes = slopes.to(logits.dtype)
        if slopes is not None:
            logits = logits + slopes.view(1, H, 1, 1) * (ki - qi).to(logits.dtype)
        # ---- CARA v3：可学相对位置查表（softmax 前；i−j = qi−ki）----
        relpos = getattr(self, "cara_relpos", None)
        if relpos is not None:
            max_d = relpos.shape[1] - 1
            dist_rel = (qi - ki).clamp(min=0, max=max_d)
            logits = logits + relpos[:, dist_rel].unsqueeze(0).to(logits.dtype)
        future = ki > qi                                      # True = 屏蔽
        logits = logits.masked_fill(future.unsqueeze(0).unsqueeze(0), float("-inf"))
        att = F.softmax(logits, dim=-1)
        att = torch.nan_to_num(att, nan=0.0)
        att = self.dropout(att)
        v = x.view(B, L, H, D).transpose(1, 2)                # (B,H,L,D)
        # ---- CARA v3：低秩 V 旁路（Bv 零初始化 → 初始 Δ=0）----
        vo_av = getattr(self, "vo_Av", None)
        if vo_av is not None:
            r_vo = vo_av.shape[0]
            z_v = torch.matmul(x.reshape(-1, d), vo_av.t()).view(B, L, r_vo)
            dv = torch.einsum("blr,hdr->bhld",
                              z_v.to(self.vo_Bv.dtype), self.vo_Bv)
            v = v + dv.to(v.dtype)
        out = att @ v                                         # (B,H,L,D)
        # ---- CARA v2：每头标量输出门控（>0 时构造了 cara_gate）----
        cara_gate = getattr(self, "cara_gate", None)
        if cara_gate is not None:
            out = out * cara_gate.view(1, H, 1, 1).to(out.dtype)
        out = out.transpose(1, 2).reshape(B, L, d)
        # ---- CARA v3：低秩 O 旁路（Bo 零初始化 → 初始 Δ=0；作用于门控后的 out）----
        vo_ao = getattr(self, "vo_Ao", None)
        if vo_ao is not None:
            u_o = torch.matmul(out, vo_ao.t())                 # (B,L,r)
            d_o = torch.matmul(u_o.to(self.vo_Bo.dtype), self.vo_Bo.t())
            out = out + d_o.to(out.dtype)
        return out, None

    def forward(self, x: torch.Tensor, kv_cache: dict | None = None,
                return_cache: bool = False, token_ids: torch.Tensor | None = None):
        """
        x: (B, L, d_model)
        kv_cache: {"k": (B,H,Lc,D), "v": (B,H,Lc,D)} 或 None
        token_ids: (B, L) token 索引，仅在 relation_gate=True 时需要
        返回: (out, new_cache)
        """
        B, L, _ = x.shape
        H, D = self.n_heads, self.head_dim
        if ATTN_NATIVE == "CARA":
            return self._cara_forward(x, token_ids, kv_cache)
        if ATTN_NATIVE != "none":
            return self._native_forward(x, token_ids, kv_cache)
        offset = 0 if kv_cache is None else kv_cache["k"].shape[-2]

        if ATTN_CODE_ON:
            # A 方案：每个位置的投影由该位置 token 的码生成
            assert token_ids is not None, "ATTN_CODE_ON 需要 token_ids"
            ids_cur = token_ids[:, -L:]                          # KV cache 时只取本次位置
            xf = x.reshape(-1, self.d_model)
            idf = ids_cur.reshape(-1)
            q = self.cq(xf, idf).view(B, L, H, D).transpose(1, 2)
            k = self.ck(xf, idf).view(B, L, H, D).transpose(1, 2)
            v = self.cv(xf, idf).view(B, L, H, D).transpose(1, 2)
        else:
            q = self.wq(x).view(B, L, H, D).transpose(1, 2)      # (B,H,L,D)
            k = self.wk(x).view(B, L, H, D).transpose(1, 2)
            v = self.wv(x).view(B, L, H, D).transpose(1, 2)

        if self.use_rope:
            q = self._apply_rope(q, offset)
            k = self._apply_rope(k, offset)

        if kv_cache is not None:
            k = torch.cat([kv_cache["k"], k], dim=-2)
            v = torch.cat([kv_cache["v"], v], dim=-2)

        Lk = k.shape[-2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D)            # (B,H,L,Lk)

        # ---- D 探针：关系码相似度偏置（softmax 内；与 KV cache 的 query 行对齐）----
        if getattr(self, "rel_bias", None) is not None and token_ids is not None:
            sim = self._code_rel_sim(token_ids)                    # (B, Lk, Lk)
            if sim.shape[-2] != L:
                sim = sim[..., -L:, :]
            bias = self.rel_bias.view(1, H, 1, 1).to(att.dtype) * sim.unsqueeze(1).to(att.dtype)
            att = att + bias

        # ---- 双向关系门（乘在 softmax 内部）----
        # 形状流（务必按此理解，此处踩过坑）：
        #   att      : (B, H,  L, Lk)   L = 本次前向的 query 位置数
        #   g        : (B, Hr, Lk, Lk)  关系是【token 对】之间的，与本次前向无关
        #   g 切片后 : (B, Hr, L, Lk)   选出本次 query 对应的那些行
        #
        # ⚠️ 踩过的坑：曾经写成 `token_ids[:, -L:]` —— 意图是「取本次 query 的
        #    token」，但 L 是【本次前向的 query 数】，不是序列长度。KV cache
        #    场景下 L=1 而 token_ids 是完整序列，于是被切成 (B,1)，门退化成
        #    只有一个 token 的自关系（恒为 1 + γ·|u|²/√r），与历史的全部关系
        #    被丢掉。结果 cache 路径与全前缀路径不一致，但【不报错】。
        #
        # 正确做法：门始终用【完整序列】计算，再按 query 位置取行。
        # token_ids 必须覆盖序列 [0, offset+L)，即包含 cache 部分。
        if self.relation_gate and token_ids is not None:
            g = self._relation_gate(token_ids)                    # (B,Hr,Lk,Lk)
            if g is not None:
                if g.shape[-2] != L:
                    # 本次 query 对应序列末尾的 L 个位置
                    g = g[..., -L:, :]
                if g.shape[1] != H:
                    # 关系头数少于注意力头数时广播
                    rep = H // g.shape[1]
                    g = g.repeat_interleave(rep, dim=1) if rep > 1 else g
                att = att * g.to(att.dtype)

        # 因果掩码：query 位置 i 只能看 key 位置 <= offset+i
        qi = torch.arange(L, device=x.device).unsqueeze(1) + offset
        ki = torch.arange(Lk, device=x.device).unsqueeze(0)
        mask = ki > qi                                            # True = 屏蔽
        att = att.masked_fill(mask, float("-inf"))

        att = F.softmax(att, dim=-1)
        # 防止整行被屏蔽时 softmax 产生 NaN（首 token 之前无 key 的情形）
        att = torch.nan_to_num(att, nan=0.0)
        att = self.dropout(att)

        out = (att @ v).transpose(1, 2).reshape(B, L, self.d_model)
        if ATTN_CODE_ON:
            out = self.co(out.reshape(-1, self.d_model), idf).view(B, L, self.d_model)
        else:
            out = self.wo(out)

        new_cache = {"k": k, "v": v} if return_cache else None
        return out, new_cache

    def relation_matrix(self, token_ids: torch.Tensor) -> torch.Tensor:
        """返回去归一化的关系分数 <u_i,u_j>/sqrt(r)，(B, L, L)。诊断与可视化用。"""
        if not self.relation_gate:
            raise RuntimeError("本层未启用关系门")
        with torch.no_grad():
            u = self.rel_embed(token_ids)
            s = torch.matmul(u, u.transpose(-2, -1))
            return s / math.sqrt(max(self.relation_dim, 1))


# =====================================================================
# Transformer Block
# =====================================================================

class CodeTransformerBlock(nn.Module):
    """Pre-LN Transformer block，注意力为全局权重，FFN 可选权重码生成。

    结构：
        x = x + attn(norm1(x))
        x = x + ffn(norm2(x))
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 code_table: WeightCodeTable | None = None,
                 ffn_mode: str = "global", dropout: float = 0.0,
                 use_rope: bool = True, max_len: int = 512,
                 relation_gate: bool = False, n_relation: int = 0,
                 relation_dim: int = 16, relation_heads: int = 1,
                 moe_d_ff: int = 256, moe_k: int = 16,
                 moe_k_active: int = 4, moe_rank: int = 16,
                 layer_idx: int = 0):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model, n_heads, dropout, use_rope, max_len,
            relation_gate=relation_gate, n_relation=n_relation,
            relation_dim=relation_dim, relation_heads=relation_heads,
            code_table=code_table, layer_idx=layer_idx)
        self.norm2 = nn.RMSNorm(d_model) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d_model)

        self.ffn_mode = ffn_mode
        if ffn_mode == "global":
            self.w1 = nn.Linear(d_model, d_ff, bias=False)
            self.w2 = nn.Linear(d_ff, d_model, bias=False)
        elif ffn_mode == "code":
            # 用权重码生成 FFN 的第一层（示范用；大词表下代价高）
            from .model import CodeWeightLinear
            assert code_table is not None, "ffn_mode='code' 需要 code_table"
            self.code_ffn = CodeWeightLinear(d_model, d_ff, code_table, use_scale=True)
            self.w2 = nn.Linear(d_ff, d_model, bias=False)
        elif ffn_mode == "moe":
            # MoE 式稀疏 FFN：路由由码决定，零额外路由参数
            from .moe_ffn import MoEConfig, MoECodeFFN
            assert code_table is not None, "ffn_mode='moe' 需要 code_table"
            self.code_ffn = MoECodeFFN(
                MoEConfig(d_model=d_model, d_ff=moe_d_ff,
                          k_experts=moe_k, k_active=moe_k_active,
                          rank=moe_rank), code_table)
            self.w2 = None            # MoE 模块自带 down 投影
        else:
            raise ValueError(f"未知 ffn_mode: {ffn_mode}")

    def forward(self, x, word_ids=None, kv_cache=None, return_cache=False,
                token_ids=None):
        # 关系门需要的是【每个位置】的 token 索引；word_ids 是 (B,)，
        # 在预训练里同一序列的 token 属于同一个"词"，与位置索引不同。
        # 因此关系门单独接收 token_ids (B, L)；缺省时退回 word_ids 广播。
        rel_ids = token_ids
        if rel_ids is None and word_ids is not None:
            rel_ids = word_ids.unsqueeze(1).expand(x.shape[0], x.shape[1])

        h, new_cache = self.attn(self.norm1(x), kv_cache, return_cache,
                                 token_ids=rel_ids)
        x = x + h
        hn = self.norm2(x)
        if self.ffn_mode == "global":
            x = x + self.w2(F.silu(self.w1(hn)))
        elif self.ffn_mode == "moe":
            # 按位置施加稀疏码权重：展平成 (B*L, d)，token 索引同步扩展
            B, L, d = hn.shape
            wid = self._ffn_token_ids(hn, token_ids, word_ids)
            hf = self.code_ffn(hn.reshape(B * L, d), wid).reshape(B, L, -1)
            x = x + hf
        else:
            # 按位置施加码权重：把 (B,L,d) 展平成 (B*L,d)，word_ids 同步扩展
            #
            # ⚠️ 这里原先只支持「每序列一个词」的 word_ids (B,)：直接
            # word_ids.unsqueeze(1).expand(B, L) 在 decoder-only LM 上会抛
            #   RuntimeError: expand(LongTensor{[B,1,L]}, size=[B,L])
            # 因为预训练时传进来的 word_ids 本身就是逐位置的 (B, L)。
            # MoE 分支早就改用 _ffn_token_ids 做逐位置对齐（含 KV cache 的
            # 末 L 位裁剪），code 分支漏了 —— 这就是 code 模式一直跑不进 LM 的原因。
            # 现在两者走同一套逻辑：优先 token_ids，缺省退回 word_ids 广播。
            B, L, d = hn.shape
            wid = self._ffn_token_ids(hn, token_ids, word_ids)
            hf = self.code_ffn(hn.reshape(B * L, d), wid).reshape(B, L, -1)
            x = x + self.w2(F.silu(hf))
        return x, new_cache

    @staticmethod
    def _ffn_token_ids(hn, token_ids, word_ids):
        """MoE 前向需要的逐位置 token 索引，展平为 (B*L,)。

        优先用 token_ids（逐位置）；缺省退回 word_ids（逐序列广播）。

        ⚠️ 必须把 token_ids 对齐到【本次前向的位置数】。生成时走 KV cache，
        hn 只有 1 个位置而 token_ids 是完整序列 —— 直接 reshape(-1) 会得到
        长度不匹配的张量（曾报 512 vs 1024）。这与关系门踩的是同一类坑：
        L 是「本次前向的 query 数」，不是序列长度。
        """
        B, L, _ = hn.shape
        if token_ids is not None:
            ids = token_ids
            if ids.dim() == 1:
                ids = ids.unsqueeze(0)
            if ids.shape[1] != L:
                # 本次 query 对应序列末尾的 L 个位置
                ids = ids[:, -L:]
            if ids.shape[1] != L:
                raise ValueError(
                    f"token_ids 长度 {ids.shape[1]} 与位置数 {L} 不匹配")
            return ids.reshape(-1)
        if word_ids is not None:
            return word_ids.unsqueeze(1).expand(B, L).reshape(-1)
        raise ValueError("ffn_mode='moe' 需要 token_ids 或 word_ids")
        return x, new_cache


# =====================================================================
# 完整的 BNN-Transformer 语言模型
# =====================================================================

@dataclass
class TransformerConfig:
    vocab_size: int
    n_words: int
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 0                    # 0 表示 4*d_model
    max_len: int = 256
    dropout: float = 0.0
    use_rope: bool = True
    attn_mode: str = "global"        # global | code | hybrid
    ffn_mode: str = "global"         # global | code | moe
    head_mode: str = "linear"        # linear（tied embed）| code（TwoLayerCodeHead 两层推理头，2026-12-24）
    k_basis: int = 8
    rank: int = 32
    param_bits: int = 64
    tie_embedding: bool = True
    # ---- MoE ----
    moe_d_ff: int = 256              # 每个专家的中间维度
    moe_k: int = 16                  # 专家（基矩阵）总数
    moe_k_active: int = 4            # 每 token 激活几个
    moe_rank: int = 16               # 每个专家的低秩
    # ---- 双向关系门 ----
    relation_gate: bool = False      # 是否启用 token 间关系门
    relation_dim: int = 16           # 关系向量维度 r
    relation_heads: int = 1          # 关系头数（1 = 所有注意力头共享一个门）


class BNNTransformerLM(nn.Module):
    """BNN 语言模型：全局注意力主干 + 可选的 per-token 权重码机制。

    与旧版 BNNWordLM 的区别：
        旧版 mean-pool → 2 层线性，上下文固定，token 间无交互。
        本版是标准 decoder-only Transformer：嵌入 → N × Block → 输出头，
        带因果注意力、RoPE、KV cache。
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        d_ff = cfg.d_ff if cfg.d_ff > 0 else 4 * d

        self.embed = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.embed.weight, std=0.02)

        # 权重码表（仅当需要 per-token 机制时创建）
        self.code_table = None
        if cfg.ffn_mode in ("code", "moe") or cfg.attn_mode in ("code", "hybrid"):
            from .model import WeightCodeConfig
            wcfg = WeightCodeConfig(k_basis=cfg.k_basis, rank=cfg.rank,
                                    param_bits=cfg.param_bits)
            self.code_table = WeightCodeTable(cfg.n_words, wcfg)

        self.blocks = nn.ModuleList([
            CodeTransformerBlock(d, cfg.n_heads, d_ff,
                                 code_table=self.code_table, ffn_mode=cfg.ffn_mode,
                                 dropout=cfg.dropout, use_rope=cfg.use_rope,
                                 max_len=cfg.max_len,
                                 relation_gate=cfg.relation_gate,
                                 n_relation=cfg.n_words,
                                 relation_dim=cfg.relation_dim,
                                 relation_heads=cfg.relation_heads,
                                 moe_d_ff=cfg.moe_d_ff, moe_k=cfg.moe_k,
                                 moe_k_active=cfg.moe_k_active,
                                 moe_rank=cfg.moe_rank,
                                 layer_idx=i)
            for i in range(cfg.n_layers)
        ])
        if (ATTN_NATIVE == "CARA" and ATTN_CARA_KEY_CTX
                and ATTN_CARA_KEYS == "static"):
            print("[CARA] ATTN_CARA_KEY_CTX=True 在 keys='static' 下被忽略（不建 ctx_* 参数）")
        self.norm_f = nn.RMSNorm(d) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d)
        self.head_mode = getattr(cfg, "head_mode", "linear")
        if self.head_mode == "code":
            # 两层推理头（D10/D12 原型）：logits 由 hash 位码 + param 关系码的相似度给出
            from .code_head import TwoLayerCodeHead
            assert self.code_table is not None, "head_mode=code 需要 code_table（ffn_mode=code/moe）"
            self.lm_head = None
            self.code_head = TwoLayerCodeHead(d, self.code_table, cfg.vocab_size)
        else:
            self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
            if cfg.tie_embedding:
                self.lm_head.weight = self.embed.weight

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, word_ids: torch.Tensor | None = None,
                kv_caches: list | None = None, return_caches: bool = False,
                token_ids: torch.Tensor | None = None):
        """x: (B, L) token 索引。返回 (logits, new_caches)。

        token_ids: 关系门用的 token 索引，(B, L)。缺省时退回 x 本身
                   （预训练场景下 x 就是 token 索引，正是我们想要的）。
        generate 时需显式传入【完整序列】的 token_ids，见 generate()。
        """
        h = self.embed(x)
        rel_ids = token_ids if token_ids is not None else x
        new_caches = [] if return_caches else None
        for i, blk in enumerate(self.blocks):
            c = None if kv_caches is None else kv_caches[i]
            h, nc = blk(h, word_ids, c, return_caches, token_ids=rel_ids)
            if return_caches:
                new_caches.append(nc)
        hn = self.norm_f(h)
        if self.head_mode == "code":
            logits = self.code_head(hn)
        else:
            logits = self.lm_head(hn)
        return logits, new_caches

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 32,
                 temperature: float = 1.0, top_k: int | None = None,
                 eos_id: int | None = None, word_ids: torch.Tensor | None = None):
        """自回归生成（带 KV cache）。idx: (B, L0)。
        B/C（ATTN_NATIVE）模式没有 KV cache → 每步全前缀重算（仅慢，结果一致）。"""
        self.eval()
        if ATTN_NATIVE != "none":
            out = idx
            for step in range(max_new_tokens):
                logits, _ = self.forward(out, word_ids, None, return_caches=False, token_ids=out)
                logits = logits[:, -1, :] / max(temperature, 1e-6)
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
                out = torch.cat([out, nxt], dim=1)
                if eos_id is not None and bool((nxt == eos_id).all()):
                    break
            return out
        caches = None
        out = idx
        for step in range(max_new_tokens):
            cur = out if caches is None else out[:, -1:]
            # 关系门需要完整序列的 token 索引（关系是与历史 token 的，
            # 不只是当前这一个），因此这里始终传 out 而不是 cur。
            logits, caches = self.forward(cur, word_ids, caches, return_caches=True,
                                          token_ids=out)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            out = torch.cat([out, nxt], dim=1)
            if eos_id is not None and bool((nxt == eos_id).all()):
                break
        return out

    def n_params(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        per_token = 0
        if self.code_table is not None:
            per_token = self.code_table.param_shadow.numel()
        return {"total": total, "per_token": per_token, "shared": total - per_token}


def build_transformer(vocab_size: int, n_words: int, preset: str = "tiny", **kw):
    """按预设规模构造。参数量为实测值，见 selftest_attention.py 的输出。

    可选 kw（透传到 TransformerConfig）：
        relation_gate=True    启用双向关系门
        relation_dim=16       关系向量维度
        relation_heads=1      关系头数
    """
    presets = {
        # 名称:      d_model, n_heads, n_layers, d_ff, max_len
        "nano":  dict(d_model=128, n_heads=4, n_layers=2, d_ff=512,  max_len=256),
        "tiny":  dict(d_model=256, n_heads=4, n_layers=4, d_ff=1024, max_len=256),
        "small": dict(d_model=384, n_heads=6, n_layers=6, d_ff=1536, max_len=512),
        "base":  dict(d_model=512, n_heads=8, n_layers=8, d_ff=2048, max_len=512),
    }
    if preset not in presets:
        raise ValueError(f"未知预设 {preset}，可选 {list(presets)}")
    # 允许 kw 覆盖预设项（否则会与预设里的同名键冲突）
    merged = dict(presets[preset])
    merged.update(kw)
    cfg = TransformerConfig(vocab_size=vocab_size, n_words=n_words, **merged)
    return BNNTransformerLM(cfg)
