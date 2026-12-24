# -*- coding: utf-8 -*-
"""
Cabinet-BNN 语言模型训练（带因果注意力的 Transformer）。

这是「从零预训练」路径的第一次真实尝试：
    语料：中文维基 110.8 M tokens（词表 32k BPE）
    模型：BNNTransformerLM（因果注意力 + RoPE + KV cache）
    目标：验证架构能否训出「语法通顺的中文」

用法：
    # 快速验证（约 10 分钟）
    python scripts/08_train_lm.py --preset nano --max-steps 800

    # 完整训练
    python scripts/08_train_lm.py --preset tiny --max-steps 20000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cabinet_bnn.bnn.attention import build_transformer


# ---------------------------------------------------------------- 数据

class TokenStream:
    """uint16 token 流的内存映射读取器。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"找不到 {self.path}")
        self.arr = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.n = len(self.arr)

    def batch(self, bs: int, ctx: int, rng: np.random.Generator, device):
        """随机采样一批 (x, y)，y 为 x 右移一位。"""
        ix = rng.integers(0, self.n - ctx - 1, size=bs)
        x = np.stack([np.asarray(self.arr[i : i + ctx], dtype=np.int64) for i in ix])
        y = np.stack([np.asarray(self.arr[i + 1 : i + ctx + 1], dtype=np.int64) for i in ix])
        return (torch.from_numpy(x).to(device, non_blocking=True),
                torch.from_numpy(y).to(device, non_blocking=True))


# ---------------------------------------------------------------- 学习率

def lr_at(step: int, args) -> float:
    """线性 warmup + 余弦退火。"""
    if step < args.warmup:
        return args.lr * (step + 1) / max(args.warmup, 1)
    if step >= args.max_steps:
        return args.min_lr
    prog = (step - args.warmup) / max(args.max_steps - args.warmup, 1)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))


# ---------------------------------------------------------------- 评测

@torch.no_grad()
def evaluate(model, stream: TokenStream, args, device, n_batches: int = 20) -> float:
    model.eval()
    rng = np.random.default_rng(1234)
    losses = []
    for _ in range(n_batches):
        x, y = stream.batch(args.batch_size, args.ctx, rng, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   y.reshape(-1), reduction="mean")
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def sample_text(model, tok, args, device, prompt: str = "", n: int = 60,
                temperature: float = 0.9, top_k: int = 40) -> str:
    model.eval()
    if prompt:
        ids = tok.encode(prompt).ids
        idx = torch.tensor([ids], dtype=torch.long, device=device)
    else:
        idx = torch.tensor([[tok.token_to_id("<bos>")]], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=n, temperature=temperature, top_k=top_k)
    model.train()
    return tok.decode(out[0].tolist())


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser(description="Cabinet-BNN 语言模型训练")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/corpus")
    ap.add_argument("--preset", default="nano",
                    choices=["nano", "tiny", "small", "base"])
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/lm")
    ap.add_argument("--ffn-mode", default="global", choices=["global", "code", "moe"])
    ap.add_argument("--k-basis", type=int, default=8)
    ap.add_argument("--rank", type=int, default=32)
    # ---- 适配器实验（DESIGN.md ②）：冻结基座，只训练 LoRA 或码表 ----
    ap.add_argument("--lora-rank", type=int, default=0,
                    help=">0 时给 wq/wk/wv/wo/w1/w2 注入 LoRA，rank 为该值")
    ap.add_argument("--lora-alpha", type=float, default=None,
                    help="LoRA 缩放 α，缺省等于 rank")
    ap.add_argument("--freeze-base", action="store_true",
                    help="冻结全部参数，只训练 LoRA / 码表（需配合 --lora-rank 或 --adapt-code-table）")
    ap.add_argument("--adapt-code-table", action="store_true",
                    help="只训练 code_table.param_shadow（码表适应臂）")
    # ---- 激活消融（诊断：把「码生成权重」与「二值激活」分开归因）----
    ap.add_argument("--act-mode", default="sign", choices=["sign", "identity"],
                    help="输出端二值激活：sign=默认；identity=绕过二值化（消融）")
    ap.add_argument("--code-mode", default=None, choices=["sign", "identity"],
                    help="码位符号：sign=论文的 ±1 硬码位；identity=连续软码位；"
                         "缺省跟随 --act-mode（兼容旧命令）")
    ap.add_argument("--gate-init-scale", type=float, default=None,
                    help="把 CodeWeightLinear.scale 初始化为该值（sign 码位下对齐初始幅度，"
                         "软码位等效幅度约 0.017）")
    ap.add_argument("--gate-scale-mult", type=float, default=1.0,
                    help="在 init-from/resume 载入之后，把 CodeWeightLinear.scale 整体乘该系数"
                         "（暖启动：软码位→硬 ±1 时乘 mean|p| 以保持前向函数）")
    ap.add_argument("--shadow-lr-mult", type=float, default=1.0,
                    help="param_shadow 的 lr 相对 args.lr 的倍数（sign 码位下 STE 噪声调参）")
    ap.add_argument("--shadow-wd", type=float, default=None,
                    help="param_shadow 的 weight decay（缺省跟随 --weight-decay）")
    ap.add_argument("--code-anneal", action="store_true",
                    help="sign 码位用 tanh(β·shadow) 从软到硬退火训练；最终 ckpt 仍记 code_mode=sign")
    ap.add_argument("--anneal-beta-start", type=float, default=10.0)
    ap.add_argument("--anneal-beta-end", type=float, default=500.0)
    ap.add_argument("--anneal-frac", type=float, default=0.8,
                    help="β 在前这比例步内几何增长到 end，之后恒定")
    # ---- D 探针：注意力关系码距偏置（2026-12-24）----
    ap.add_argument("--attn-rel-bias", default="none", choices=["none", "cos", "hamming"],
                    help="注意力 logits 加 β_h·sim(关系码)：none / cos（浮点余弦）/ hamming（±1 码 STE）")
    ap.add_argument("--rel-bias-init", type=float, default=0.1)
    ap.add_argument("--attn-code", action="store_true",
                    help="A 方案：注意力 q/k/v/o 投影由码生成（低秩，与 FFN 同一套 s）")
    ap.add_argument("--attn-code-rank", type=int, default=32)
    ap.add_argument("--head-mode", default="linear", choices=["linear", "code"],
                    help="输出头：linear=tied embed（旧）；code=两层推理头（hash 位码 + param 关系码相似度）")
    ap.add_argument("--attn-native", default="none", choices=["none", "B", "C", "CARA"],
                    help="B=纯码距注意力；C=关系码 top-k 稀疏邻居图（均无全局 Q/K/V/O 投影）；"
                         "CARA=码寻址检索注意力（见 --attn-cara-keys）")
    ap.add_argument("--attn-native-topk", type=int, default=16)
    ap.add_argument("--attn-native-temp", type=float, default=4.0)
    ap.add_argument("--attn-cara-keys", default="mix", choices=["mix", "hash", "param", "static"],
                    help="CARA 键/查询头类型：mix=前 H//2 头 hash 码、其余 param 关系码；"
                         "hash=全 hash；param=全 param；static=同 mix 但查询用 token 自身码方向（无 W_Q）")
    # ---- CARA v2 开关（相互独立、默认全关；关闭时行为与旧 CARA 完全一致）----
    ap.add_argument("--attn-cara-alibi", default="off", choices=["off", "fixed", "learned"],
                    help="CARA ALiBi 式距离偏置：off=关；fixed=固定斜率 m0·ratio^h；"
                         "learned=每层 H 个可学斜率 raw_h（初值等效 fixed）")
    ap.add_argument("--attn-cara-alibi-m0", type=float, default=0.30,
                    help="ALiBi 斜率基准 m0（h=0 头）；learned 下为初值")
    ap.add_argument("--attn-cara-alibi-ratio", type=float, default=0.65,
                    help="ALiBi 头间斜率比例 ratio：m_h = m0·ratio^h")
    ap.add_argument("--attn-cara-gate", type=float, default=0.0,
                    help="CARA 每头标量输出门控初值；<=0 关闭（不建参数、不乘）")
    ap.add_argument("--attn-cara-key-ctx", action="store_true",
                    help="CARA 低秩上下文键残差（仅非 static 生效；static 忽略不建参数）")
    ap.add_argument("--attn-cara-key-rank", type=int, default=8,
                    help="上下文键残差低秩维数 rank")
    ap.add_argument("--attn-cara-key-gamma", type=float, default=0.05,
                    help="上下文键残差幅度初值 gamma_h（每头标量）")
    # ---- CARA v3 开关（相互独立、默认全关；关闭时行为/state_dict 与旧 CARA 完全一致）----
    ap.add_argument("--attn-cara-relpos", action="store_true",
                    help="CARA 可学相对位置查表（每层 (H, rel_max)；初值 alibi 等价固定斜率表）")
    ap.add_argument("--attn-cara-relpos-max", type=int, default=256,
                    help="相对位置查表长度（最大距离 + 1）")
    ap.add_argument("--attn-cara-relpos-init", default="alibi", choices=["alibi", "zero"],
                    help="相对位置表初值：alibi = -(m0·ratio^h)·d；zero = 全零")
    ap.add_argument("--attn-cara-vo-rank", type=int, default=0,
                    help="CARA 低秩 V/O 旁路适配器 rank：0=关；>0 启用（Bv/Bo 零初始化）；<0 报错")
    # ---- 权重量化（BitNet b1.58 式：三值权重 + 连续激活）----
    ap.add_argument("--weight-quant", default="none", choices=["none", "ternary"],
                    help="ternary=权重三值化（U/V 与 nn.Linear），配合 "
                         "--act-mode identity 即 b1.58 的取舍")
    # ---- MoE ----
    ap.add_argument("--moe-d-ff", type=int, default=256,
                    help="每个专家的中间维度")
    ap.add_argument("--moe-k", type=int, default=16, help="专家（基矩阵）总数")
    ap.add_argument("--moe-k-active", type=int, default=4,
                    help="每个 token 激活几个专家")
    ap.add_argument("--moe-rank", type=int, default=16, help="每个专家的低秩")
    ap.add_argument("--resume", type=Path, default=None)
    # ---- 关系门 ----
    ap.add_argument("--relation-gate", action="store_true",
                    help="启用双向注意力关系门")
    ap.add_argument("--relation-dim", type=int, default=16,
                    help="关系向量维度 r")
    ap.add_argument("--relation-heads", type=int, default=1,
                    help="关系头数（1 = 所有注意力头共享一个门）")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="从该 checkpoint 【只加载模型权重】后开始新训练"
                         "（优化器与步数重置）。与 --resume 的区别："
                         "--resume 是继续同一轮，--init-from 是换配置重新开始")
    ap.add_argument("--allow-partial-init", action="store_true",
                    help="允许 --init-from 时部分权重缺失（例如换 FFN 类型）。"
                         "注意力主干仍然必须完整匹配，否则拒绝继续")
    ap.add_argument("--reset-ffn", action="store_true",
                    help="与 --init-from 配合：加载主干权重后，把 FFN 重新随机初始化。"
                         "用于公平消融 —— 让「标准 FFN」与「代码生成 FFN / MoE」"
                         "从【同一个起点】出发，唯一差异只有 FFN 类型。"
                         "若不重置，对照组的 FFN 是已训练的，实验组是随机的，"
                         "两组不可比（这是之前实验作废的原因）。")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Cabinet-BNN 语言模型训练")
    print("=" * 78)
    print(f"  设备 {device}  精度 {args.dtype}")
    if device.type == "cuda":
        print(f"  GPU {torch.cuda.get_device_name(0)}  "
              f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")

    # ---- 数据 ----
    stats = json.loads((args.data_dir / "data_stats.json").read_text(encoding="utf-8"))
    train = TokenStream(args.data_dir / "train.bin")
    val = TokenStream(args.data_dir / "val.bin")
    print(f"[数据] 词表 {stats['vocab_size']:,}  "
          f"train {train.n/1e6:.1f} M tokens  val {val.n/1e6:.2f} M tokens")

    from tokenizers import Tokenizer
    tok_path = args.data_dir / "tokenizer.json"
    if not tok_path.exists():
        # ⚠️ 自动补全：23_encode_corpus.py 用 --tok 指向别处的 tokenizer，
        #    但【不会】把它复制到输出目录，导致训练时报「找不到 tokenizer.json」。
        #    这个坑已经踩过两次（corpus_mixed 与 corpus_clean）。
        #    这里在 data/ 下找同词表的 tokenizer 自动补上，而不是让训练崩掉。
        candidates = sorted((ROOT / "data").glob("*/tokenizer.json"),
                            key=lambda p: -p.stat().st_size)
        src = None
        for cand in candidates:
            if cand.parent == args.data_dir:
                continue
            try:
                probe = Tokenizer.from_file(str(cand))
                if probe.get_vocab_size() == stats["vocab_size"]:
                    src = cand
                    break
            except Exception:
                continue
        if src is None:
            raise SystemExit(
                f"缺少 {tok_path}，且 data/ 下找不到词表同为 "
                f"{stats['vocab_size']} 的 tokenizer。请手动放置。")
        import shutil
        shutil.copy2(src, tok_path)
        print(f"[数据] tokenizer.json 缺失，已从 {src.parent.name}/ 自动补全"
              f"（词表 {stats['vocab_size']:,} 一致）")
    tok = Tokenizer.from_file(str(tok_path))

    # ---- D 探针：注意力关系码距偏置（必须在建模前设置——决定是否建 rel_bias 参数）----
    from cabinet_bnn.bnn import attention as _bnn_attn
    _bnn_attn.REL_BIAS_KIND = args.attn_rel_bias
    _bnn_attn.REL_BIAS_INIT = args.rel_bias_init
    _bnn_attn.ATTN_CODE_ON = bool(args.attn_code)
    _bnn_attn.ATTN_CODE_RANK = int(args.attn_code_rank)
    _bnn_attn.ATTN_NATIVE = args.attn_native
    _bnn_attn.ATTN_NATIVE_TOPK = int(args.attn_native_topk)
    _bnn_attn.ATTN_NATIVE_TEMP = float(args.attn_native_temp)
    _bnn_attn.ATTN_CARA_KEYS = args.attn_cara_keys
    _bnn_attn.ATTN_CARA_ALIBI = args.attn_cara_alibi
    _bnn_attn.ATTN_CARA_ALIBI_M0 = float(args.attn_cara_alibi_m0)
    _bnn_attn.ATTN_CARA_ALIBI_RATIO = float(args.attn_cara_alibi_ratio)
    _bnn_attn.ATTN_CARA_GATE = float(args.attn_cara_gate)
    _bnn_attn.ATTN_CARA_KEY_CTX = bool(args.attn_cara_key_ctx)
    _bnn_attn.ATTN_CARA_KEY_RANK = int(args.attn_cara_key_rank)
    _bnn_attn.ATTN_CARA_KEY_GAMMA = float(args.attn_cara_key_gamma)
    _bnn_attn.ATTN_CARA_RELPOS = bool(args.attn_cara_relpos)
    _bnn_attn.ATTN_CARA_RELPOS_MAX = int(args.attn_cara_relpos_max)
    _bnn_attn.ATTN_CARA_RELPOS_INIT = args.attn_cara_relpos_init
    _bnn_attn.ATTN_CARA_VO_RANK = int(args.attn_cara_vo_rank)
    if args.attn_rel_bias != "none":
        print(f"[D 探针] 注意力关系码距偏置：kind={args.attn_rel_bias}  β 初始={args.rel_bias_init}"
              f"（每层每头一个可学标量；加在 softmax 之前）")
    if args.attn_code:
        print(f"[A 方案] 注意力 q/k/v/o 投影 = 码生成低秩（rank={args.attn_code_rank}，k={args.k_basis}）")
    if args.attn_native in ("B", "C"):
        print(f"[B/C] 纯码距注意力 attn_native={args.attn_native} topk={args.attn_native_topk} "
              f"τ init={args.attn_native_temp}（无全局 Q/K/V/O 投影，value=隐状态头切片）")
    if args.attn_native == "CARA":
        _alibi = args.attn_cara_alibi
        if _alibi != "off":
            _alibi += f"(m0={args.attn_cara_alibi_m0:g},r={args.attn_cara_alibi_ratio:g})"
        if not args.attn_cara_key_ctx:
            _kctx = "False"
        elif args.attn_cara_keys == "static":
            _kctx = "True(static 忽略)"
        else:
            _kctx = (f"True(rank={args.attn_cara_key_rank},"
                     f"γ={args.attn_cara_key_gamma:g})")
        if args.attn_cara_relpos:
            _relpos = (f"True(max={args.attn_cara_relpos_max},"
                       f"init={args.attn_cara_relpos_init})")
        else:
            _relpos = "False"
        print(f"[CARA] 码寻址检索注意力 attn_cara_keys={args.attn_cara_keys} "
              f"τ init={args.attn_native_temp} "
              f"W_Q={'有（动态查询 wq(x)）' if args.attn_cara_keys != 'static' else '无（静态码方向查询）'}"
              f"（无全局 W_K/W_V/W_O，value=隐状态头切片） "
              f"alibi={_alibi} gate={args.attn_cara_gate:g} key_ctx={_kctx} "
              f"relpos={_relpos} vo_rank={args.attn_cara_vo_rank}")

    # ---- 模型 ----
    model = build_transformer(
        vocab_size=stats["vocab_size"], n_words=stats["vocab_size"],
        preset=args.preset, max_len=args.ctx,
        ffn_mode=args.ffn_mode, k_basis=args.k_basis, rank=args.rank,
        relation_gate=args.relation_gate,
        relation_dim=args.relation_dim,
        relation_heads=args.relation_heads,
        moe_d_ff=args.moe_d_ff, moe_k=args.moe_k,
        moe_k_active=args.moe_k_active, moe_rank=args.moe_rank,
        head_mode=args.head_mode,
    ).to(device)
    ps = model.n_params()
    print(f"[模型] {args.preset}  d={model.cfg.d_model} layers={model.cfg.n_layers} "
          f"heads={model.cfg.n_heads}  ctx={args.ctx}")
    print(f"       参数量 {ps['total']:,}  (per-token {ps['per_token']:,} + "
          f"共享 {ps['shared']:,})")
    if args.relation_gate:
        n_rel = sum(p.numel() for k, p in model.named_parameters() if "rel_" in k)
        print(f"       双向关系门: 开启  r={args.relation_dim}  "
              f"heads={args.relation_heads}  参数 {n_rel:,}")
    if args.ffn_mode == "moe":
        n_moe = sum(p.numel() for k, p in model.named_parameters()
                    if "code_ffn" in k)
        print(f"       MoE: k={args.moe_k} k'={args.moe_k_active} "
              f"d_ff={args.moe_d_ff} rank={args.moe_rank}  参数 {n_moe:,}")

    # ---- 权重量化（必须在第一次前向之前设置开关、在载入权重之前注入包装）----
    if args.weight_quant == "ternary":
        from cabinet_bnn.bnn import quant as _bnn_quant
        _bnn_quant.WEIGHT_QAT = True            # 码路径的 U/V 在 forward 内三值化
        n_lin = _bnn_quant.inject_ternary(model)  # 注意力/FFN 的 nn.Linear 三值化
        print(f"[量化] 三值权重已启用（{n_lin} 个 Linear + 码路径 U/V）")
        if args.act_mode != "sign":
            print("       [注意] 激活模式为 identity —— 这才是 b1.58 的取舍"
                  "（量化权重、不量化激活）")

    # ---- 激活 / 码位模式（两个独立开关，必须在第一次前向之前设置）----
    # 注意：旧代码里 ste_sign 是 binary_activation 的别名 —— ACT_MODE=identity 会同时
    # 把「输出激活」和「码位 ±1」都去掉，导致归因混淆。现在拆成两个开关：
    #   ACT_MODE  → binary_activation(y)：FFN 输出是否 sign
    #   CODE_MODE → code_sign(param_shadow)：码位 p_t 是否 ±1
    from cabinet_bnn.bnn import model as _bnn_model
    code_mode = args.code_mode or args.act_mode      # 未显式给 --code-mode 时跟随 --act-mode
    _bnn_model.ACT_MODE = args.act_mode
    _bnn_model.CODE_MODE = code_mode
    if args.act_mode != "sign" or code_mode != "sign":
        print(f"[消融] ACT_MODE={args.act_mode}（输出激活） ｜ CODE_MODE={code_mode}（码位）")
    if args.code_anneal:
        _bnn_model.CODE_MODE = "tanh"
        _bnn_model.CODE_BETA = args.anneal_beta_start
        print(f"[退火] 码位 tanh(β·shadow)：β {args.anneal_beta_start:g} → {args.anneal_beta_end:g}"
              f"（前 {args.anneal_frac:.0%} 步几何增长），之后恒定；最终 ckpt 记 code_mode={code_mode}")

    # ---- 适配器注入（必须在载入 checkpoint 之前，见下方 missing 过滤）----
    if args.lora_rank > 0:
        from cabinet_bnn.bnn.lora import inject_lora
        inject_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)
    if args.freeze_base or args.lora_rank > 0 or args.adapt_code_table:
        from cabinet_bnn.bnn.lora import (freeze_base, trainable_summary,
                                          unfreeze_lora)
        freeze_base(model)
        n_unfrozen = unfreeze_lora(model)
        if args.adapt_code_table:
            if model.code_table is None:
                raise SystemExit("--adapt-code-table 需要 code 或 moe 模式（没有码表）")
            model.code_table.param_shadow.requires_grad = True
            n_unfrozen += model.code_table.param_shadow.numel()
        summ = trainable_summary(model)
        print(f"[适配] 冻结基座，可训练 {summ['trainable']:,} / {summ['total']:,} "
              f"({summ['trainable'] / max(summ['total'], 1) * 100:.3f}%)")
        print(f"       分组 {summ['groups']}")
        if n_unfrozen == 0:
            raise SystemExit("冻结后没有任何可训练参数 —— 检查 --lora-rank / "
                             "--adapt-code-table 是否与模型结构匹配")
        if args.freeze_base and not (args.lora_rank > 0 or args.adapt_code_table):
            print("       [警告] --freeze-base 但没指定适配器，将退化为全冻结")

    # ---- 码初始化 ----
    # 踩过的坑：WeightCodeTable 的 hash_code 是【初始化为全零】的缓冲区，
    # 必须显式初始化才有值。MoE 直接拿它取模路由 —— 全零会导致取模恒为 0，
    # 16 个专家只用 4 个，而且【不报任何错】。
    # 注意：必须在载入 checkpoint 之前做，否则会覆盖已保存的码。
    if model.code_table is not None:
        with torch.no_grad():
            n_uniq = int(torch.unique(model.code_table.hash_code).numel())
        if n_uniq < 2:
            gen = torch.Generator().manual_seed(args.seed)
            h_new = torch.randint(0, 2 ** 62, (model.code_table.hash_code.numel(),),
                                  generator=gen, dtype=torch.int64)
            model.code_table.set_hash_from_u64(h_new)
            model.code_table.refresh_codes()
            print(f"[码初始化] hash_code 原为 {n_uniq} 个唯一值 -> 已重新生成")
            print(f"           [注意] 当前是随机码。接真实 HSH 码时替换 "
                  f"set_hash_from_u64 的输入即可。")
        else:
            print(f"[码初始化] 沿用已载入的码（{n_uniq:,} 个唯一值）")

    tokens_per_param = train.n / max(ps["total"], 1)
    chinchilla = ps["total"] * 20
    print(f"       tokens/param = {tokens_per_param:.1f}  "
          f"(Chinchilla 最优约 20，可用数据 {train.n/1e6:.0f} M vs 最优需求 "
          f"{chinchilla/1e6:.0f} M)")
    if tokens_per_param < 2:
        print("       [警告] 数据量远低于参数量需求，会严重过拟合。"
              "建议换更小的 preset 或加数据。")

    if args.gate_init_scale is not None:
        n_sc = 0
        with torch.no_grad():
            for m in model.modules():
                sc = getattr(m, "scale", None)
                if isinstance(sc, torch.nn.Parameter):
                    sc.fill_(float(args.gate_init_scale))
                    n_sc += 1
        print(f"[初始化] CodeWeightLinear.scale ← {args.gate_init_scale}（{n_sc} 个）")

    # ---- 优化器 ----
    decay, no_decay, shadow = [], [], []
    for n_, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n_.endswith("param_shadow"):
            shadow.append(p)
        elif n_.endswith("cara_relpos"):
            # CARA v3 可学相对位置查表（迁移自 ALiBi 先验）：按 bias/先验表处理，
            # 不做 decoupled weight decay，避免训练中把先验斜率往 0 拉。
            no_decay.append(p)
        elif p.ndim < 2:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": args.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if shadow:
        wd_s = args.weight_decay if args.shadow_wd is None else args.shadow_wd
        groups.append({"params": shadow, "weight_decay": wd_s, "lr_mult": args.shadow_lr_mult})
        if args.shadow_lr_mult != 1.0 or wd_s != args.weight_decay:
            print(f"[码位优化] param_shadow: lr×{args.shadow_lr_mult}  weight_decay={wd_s}  （其余 lr={args.lr} wd={args.weight_decay}）")
    opt = torch.optim.AdamW(
        groups,
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                 "fp32": torch.float32}[args.dtype]
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_step = 0
    if args.init_from and args.init_from.exists():
        # 只加载模型权重，优化器与步数重置 —— 用于「换配置重新训练」
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        sd = ck["model"]
        # LoRA 包装把子模块改名为 base：骨干 ckpt 的 `X.weight` 要映射到 `X.base.weight`。
        if args.lora_rank > 0:
            model_keys = set(model.state_dict().keys())
            remapped = {}
            n_map = 0
            for k, v in sd.items():
                nk = k
                if k.endswith(".weight") or k.endswith(".bias"):
                    cand = k.replace(".weight", ".base.weight").replace(
                        ".bias", ".base.bias")
                    if cand in model_keys and k not in model_keys:
                        nk = cand
                        n_map += 1
                remapped[nk] = v
            if n_map:
                print(f"[LoRA] 骨干权重键映射 {n_map} 项 → *.base.*")
            sd = remapped
        missing, unexpected = model.load_state_dict(sd, strict=False)
        rel_missing = [k for k in missing if "rel_" in k]
        moe_missing = [k for k in missing if "code_ffn" in k]
        # code_table 的缓冲区（hash_code / param_code / ...）在旧 checkpoint 里
        # 可能不存在（旧模型未启用 per-token 机制）。它们不是模型权重，
        # 初始化后即可用，不该算作「配置不匹配」。
        ct_missing = [k for k in missing if "code_table" in k]
        # LoRA 的 A/B 是本轮新加的、基座 checkpoint 里当然没有：属于预期缺失。
        lora_missing = [k for k in missing if "lora_A" in k or "lora_B" in k]
        other_missing = [k for k in missing
                         if "rel_" not in k and "code_ffn" not in k
                         and "code_table" not in k
                         and "lora_A" not in k and "lora_B" not in k]
        print(f"[初始化] 从 {args.init_from.name} 加载模型权重")
        print(f"         缺失 {len(missing)} 项（关系门 {len(rel_missing)}，"
              f"MoE/FFN {len(moe_missing)}，码表缓冲 {len(ct_missing)}，"
              f"LoRA {len(lora_missing)}，"
              f"其它 {len(other_missing)}），多余 {len(unexpected)} 项")
        if unexpected:
            print(f"         [提示] 未使用的新增键: {unexpected[:5]}")
        if other_missing:
            print(f"         [错误] 注意力主干等关键权重要缺失 {len(other_missing)} 项: "
                  f"{other_missing[:5]}")
            raise SystemExit("配置不匹配，拒绝继续（避免训练出无意义的结果）")
        if moe_missing and not args.allow_partial_init:
            print(f"         [错误] FFN 权重要缺失 {len(moe_missing)} 项。"
                  f"换 FFN 类型时请加 --allow-partial-init（FFN 将为随机初始化）")
            raise SystemExit("拒绝继续")
        print(f"         原 checkpoint step={ck.get('step', '?')}  "
              f"val_loss={ck.get('val_loss', float('nan')):.4f}")
        if moe_missing:
            print(f"         [注意] FFN 为【随机初始化】，注意力主干沿用原权重")

        # ---- 公平消融：把 FFN 重新随机初始化 ----
        # 动机：对照组若保留【已训练】的 FFN，而实验组是【随机】的，
        #       两组就不可比 —— 实验组要先花很多步把 FFN 学回来。
        #       之前 MoE 的对比正是因此作废（step 1000 时 val_loss 4.55
        #       vs 对照 2.97，还在重学 FFN）。
        # 本选项让两组都从随机 FFN 出发，唯一差异只剩 FFN 的类型。
        if args.reset_ffn:
            reset_n = 0
            reset_params = 0
            # (a) 标准 Linear 层（global 模式的 w1/w2，MoE 的 down）
            for name, mod in model.named_modules():
                if isinstance(mod, nn.Linear) and any(
                        name.endswith(s) for s in ("w1", "w2", "down")):
                    std = getattr(mod, "_reset_std", 0.02)
                    nn.init.normal_(mod.weight, std=std)
                    reset_n += 1
                    reset_params += mod.weight.numel()
            # (b) code / MoE FFN 的 U、V（是 Parameter，不是 Linear）
            cfg = model.cfg
            d_ff_eff = cfg.moe_d_ff if args.ffn_mode == "moe" else (
                cfg.d_ff if cfg.d_ff > 0 else 4 * cfg.d_model)
            for name, p in model.named_parameters():
                if "code_ffn" not in name:
                    continue
                if name.endswith(".U"):
                    b = (1.0 / max(d_ff_eff, 1)) ** 0.5
                elif name.endswith(".V"):
                    b = (1.0 / max(cfg.d_model, 1)) ** 0.5
                else:
                    continue
                with torch.no_grad():
                    p.uniform_(-b, b)
                reset_n += 1
                reset_params += p.numel()
            print(f"[重置 FFN] {reset_n} 个张量、{reset_params:,} 个参数已重新随机初始化")
            print(f"           -> 与对照组从【同一主干 + 随机 FFN】出发，"
                  f"唯一差异是 FFN 类型")
    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        print(f"[恢复] 从 step {start_step} 继续")

    if args.gate_scale_mult != 1.0:
        n_sc = 0
        with torch.no_grad():
            for m in model.modules():
                sc = getattr(m, "scale", None)
                if isinstance(sc, torch.nn.Parameter):
                    sc.mul_(float(args.gate_scale_mult))
                    n_sc += 1
        print(f"[暖启动] CodeWeightLinear.scale ×= {args.gate_scale_mult}（{n_sc} 个）")

    # ---- MoE 路由硬性检查（必须在码与权重都就位之后）----
    # 静默坍缩是本模块最容易出的问题：路由用不对，16 个专家只用 4 个，
    # 而代码不会报任何错。因此在开训前主动断言。
    if args.ffn_mode == "moe":
        mo = model.blocks[0].code_ffn
        st = mo.usage_stats()
        print(f"[路由检查] 归一化熵 {st['entropy_norm']:.4f} (1.0=完全均衡)  "
              f"使用专家 {st['experts_used']}/{st['experts_total']}  "
              f"最大占比 {st['max_share']:.3f} 最小占比 {st['min_share']:.3f}")
        try:
            mo.assert_no_collapse()
            print(f"           -> 通过：无坍缩，每个专家都被用到")
        except RuntimeError as e:
            print(f"           -> 失败：{e}")
            raise SystemExit("拒绝用坍缩的路由开始训练")

    # ---- 训练 ----
    rng = np.random.default_rng(args.seed)
    hist = {"step": [], "train_loss": [], "val_loss": [], "lr": [], "gnorm": []}
    t0 = time.time()
    best_val = float("inf")
    model.train()

    print(f"\n[训练] max_steps={args.max_steps}  batch={args.batch_size}"
          f"×{args.grad_accum}={args.batch_size*args.grad_accum}  "
          f"lr={args.lr}  warmup={args.warmup}")
    print("-" * 78)

    for step in range(start_step, args.max_steps):
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        if args.code_anneal:
            _fr = min(1.0, step / max(1.0, args.anneal_frac * args.max_steps))
            _bnn_model.CODE_BETA = float(
                args.anneal_beta_start * (args.anneal_beta_end / args.anneal_beta_start) ** _fr)

        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = train.batch(args.batch_size, args.ctx, rng, device)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, _ = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                       y.reshape(-1)) / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            total_loss += float(loss.item())

        if scaler.is_enabled():
            scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.grad_clip)
        if scaler.is_enabled():
            scaler.step(opt); scaler.update()
        else:
            opt.step()

        if (step + 1) % args.log_every == 0 or step == start_step:
            dt = time.time() - t0
            done = step + 1 - start_step
            tps = done * args.batch_size * args.grad_accum * args.ctx / max(dt, 1e-6)
            print(f"  step {step+1:>6}/{args.max_steps}  loss {total_loss:.4f}  "
                  f"lr {lr:.2e}  gnorm {float(gnorm):.2f}  "
                  f"{tps/1e3:.1f}k tok/s  {dt/60:.1f}min", flush=True)
            hist["step"].append(step + 1)
            hist["train_loss"].append(total_loss)
            hist["lr"].append(lr)
            hist["gnorm"].append(float(gnorm))

        if (step + 1) % args.eval_every == 0:
            vl = evaluate(model, val, args, device)
            ppl = math.exp(min(vl, 20))
            print(f"    [eval] step {step+1}  val_loss {vl:.4f}  ppl {ppl:.1f}", flush=True)
            hist["val_loss"].append({"step": step + 1, "loss": vl, "ppl": ppl})
            if vl < best_val:
                best_val = vl
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "step": step + 1, "val_loss": vl, "args": vars(args)},
                           args.out_dir / "best.pt")
            print(f"    [sample] {sample_text(model, tok, args, device, n=50)!r}", flush=True)

        if (step + 1) % args.save_every == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step + 1, "args": vars(args)},
                       args.out_dir / f"ckpt_{step+1}.pt")

    # ---- 收尾 ----
    vl = evaluate(model, val, args, device)
    print("\n" + "=" * 78)
    print("训练结束")
    print("=" * 78)
    print(f"  最终 val_loss {vl:.4f}  ppl {math.exp(min(vl,20)):.1f}  "
          f"最优 val_loss {best_val:.4f}  ppl {math.exp(min(best_val,20)):.1f}")
    print(f"  总用时 {(time.time()-t0)/60:.1f} 分钟")
    print("\n  生成样例：")
    for p in ["", "中国", "北京是", "他说道："]:
        print(f"    提示 {p!r:12s} -> {sample_text(model, tok, args, device, p, n=60)!r}")

    torch.save({"model": model.state_dict(), "step": args.max_steps,
                "val_loss": vl, "args": vars(args)}, args.out_dir / "final.pt")
    hist["final_val_loss"] = vl
    hist["params"] = ps
    hist["minutes"] = (time.time() - t0) / 60
    (args.out_dir / "train_history.json").write_text(
        json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  产物 -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
