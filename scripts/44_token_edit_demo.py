# -*- coding: utf-8 -*-
"""
③ 号实验：单 token 码位编辑的端到端演示。

问题（DESIGN.md ③）：能不能只改一个 token 的码、不重训主干，就改变它的行为；
以及影响是否被限制在「有界」范围？

做法：
  1. 载入已训练的 code+identity 基座（results/adapt/backbone_code/final.pt）；
  2. 选目标 token，冻结一切，只优化它的 param_shadow[t]（float 影子）；
  3. 度量：单比特翻转的效应、梯度编辑后的留出表现、全局 val、
     其他 token 的符号模式是否逐位不变、不含 t 的序列 logits 是否完全不变、
     含 t 序列的联动范围、bit-exact 回滚。

⚠️ 一个关键事实（本次实验顺带发现）：
      sign_patterns() 的 param 段只取前 k 位（k_basis）。本 LM 配置是
      k=8 / param_bits=64，所以每 token 的**有效码位只有 8 位**，其余 56 列是死参数
      （改它们对前向毫无影响，但会被计入 per-token 参数量）。
      这也是「编辑弹性不足、梯度编辑不泛化」的直接原因。

用法：
    python scripts/44_token_edit_demo.py
    python scripts/44_token_edit_demo.py --word 巴黎 --steps 200
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

OUT = ROOT / "results" / "token_edit"
OUT.mkdir(parents=True, exist_ok=True)
BACKBONE = ROOT / "results" / "adapt" / "backbone_code" / "final.pt"


def _load_adapt_module():
    spec = importlib.util.spec_from_file_location(
        "adapt43", ROOT / "scripts" / "43_adapt_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample_windows(dev, n, ctx=256, seed=0, require_token=None, max_scan=60000):
    arr = np.memmap(ROOT / "data" / "corpus_mixed" / "train.bin", dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    tries = 0
    while len(xs) < n and tries < max_scan:
        tries += 1
        i = int(rng.integers(0, len(arr) - ctx - 1))
        x = np.asarray(arr[i:i + ctx], dtype=np.int64)
        if require_token is not None and require_token not in x:
            continue
        y = np.asarray(arr[i + 1:i + ctx + 1], dtype=np.int64)
        xs.append(x)
        ys.append(y)
    return (torch.from_numpy(np.stack(xs)).to(dev),
            torch.from_numpy(np.stack(ys)).to(dev))


@torch.no_grad()
def target_ce(model, x, y, t):
    mask = (x == t)
    logits, _ = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                           reduction="none")
    m = mask.reshape(-1).float()
    n = int(m.sum().item())
    return float((loss * m).sum().item() / max(n, 1)), n


@torch.no_grad()
def val_ce(model, dev, n_batches=10):
    model.eval()
    rng = np.random.default_rng(1234)
    arr = np.memmap(ROOT / "data" / "corpus_mixed" / "val.bin", dtype=np.uint16, mode="r")
    losses = []
    for _ in range(n_batches):
        ix = rng.integers(0, len(arr) - 257, size=8)
        x = torch.from_numpy(np.stack([np.asarray(arr[i:i + 256], dtype=np.int64) for i in ix])).to(dev)
        y = torch.from_numpy(np.stack([np.asarray(arr[i + 1:i + 257], dtype=np.int64) for i in ix])).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(x)
            losses.append(float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                y.reshape(-1)).item()))
    return float(np.mean(losses))


@torch.no_grad()
def logits_of(model, x):
    model.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        l, _ = model(x)
    return l.float()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--word", default="北京")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.006)
    ap.add_argument("--backbone", type=Path, default=BACKBONE)
    args = ap.parse_args()

    t0 = time.time()
    adapt = _load_adapt_module()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.backbone.exists():
        raise SystemExit(f"缺少基座 {args.backbone}（先跑 scripts/43_adapt_compare.py）")
    model, ck = adapt.build_from_ckpt(args.backbone, ROOT / "data" / "corpus_mixed", dev)
    model.eval()
    shadow = model.code_table.param_shadow
    k = model.code_table.cfg.k_basis
    P = shadow.shape[1]
    used = min(k, P)
    print(f"  k_basis={k}  param_bits={P}  → 每 token 有效位 = {used}"
          f"（其余 {P - used} 列是死参数）")

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "data" / "corpus_mixed" / "tokenizer.json"))
    t = int(tok.encode(args.word).ids[0])
    print(f"  目标 token: {args.word!r} id={t}")

    xtr, ytr = sample_windows(dev, 64, require_token=t, seed=7)
    xev, yev = sample_windows(dev, 32, require_token=t, seed=99)
    xclean, _ = sample_windows(dev, 8, require_token=t, seed=5)
    xnone, _ = sample_windows(dev, 8, seed=5)
    xnone[xnone == t] = 0

    pre_tr, n_tr = target_ce(model, xtr, ytr, t)
    pre_target, npos = target_ce(model, xev, yev, t)
    pre_val = val_ce(model, dev)
    l_clean_pre = logits_of(model, xclean)
    l_none_pre = logits_of(model, xnone)
    rows_pre = model.code_table.sign_patterns().clone()
    orig = shadow.detach().clone()
    n_clean_t = int((xclean == t).sum().item())
    print(f"\n  编辑前: 训练窗口目标 loss={pre_tr:.4f} (n={n_tr})  "
          f"留出目标 loss={pre_target:.4f} (n={npos})  全局 val={pre_val:.4f}")

    # ---- 单比特翻转效应（粒度演示）----
    bit_effect = []
    for j in range(used):
        with torch.no_grad():
            shadow[t, j] = -orig[t, j]
        vl, _ = target_ce(model, xev, yev, t)
        bit_effect.append(round(vl - pre_target, 4))
        with torch.no_grad():
            shadow[t, j] = orig[t, j]
    with torch.no_grad():
        shadow[t, :used] = -orig[t, :used]
    allflip, _ = target_ce(model, xev, yev, t)
    with torch.no_grad():
        shadow[t, :used] = orig[t, :used]
    print("  单比特翻转对留出目标 loss 的影响（相对编辑前）:")
    print("     " + "  ".join(f"bit{j}:{d:+.3f}" for j, d in enumerate(bit_effect)))
    print(f"     全翻({used}/{used}): {allflip - pre_target:+.4f}")

    # ---- 只优化 shadow[t] ----
    shadow.requires_grad_(True)
    opt = torch.optim.Adam([shadow], lr=args.lr)
    rng = np.random.default_rng(123)
    BS = 16
    for step in range(args.steps):
        idx = rng.choice(xtr.shape[0], size=BS, replace=False)
        xb, yb = xtr[idx], ytr[idx]
        opt.zero_grad(set_to_none=True)
        mask = (xb == t)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1),
                                   reduction="none")
        m = mask.reshape(-1).float()
        loss = (loss * m).sum() / m.sum().clamp_min(1)
        loss.backward()
        if shadow.grad is not None:
            shadow.grad[:t] = 0
            shadow.grad[t + 1:] = 0
        opt.step()
        with torch.no_grad():
            shadow[:t].copy_(orig[:t])
            shadow[t + 1:].copy_(orig[t + 1:])
        if step % max(args.steps // 4, 1) == 0 or step == args.steps - 1:
            print(f"    step {step + 1:>3}  目标 loss={float(loss.item()):.4f}", flush=True)

    model.eval()
    post_tr, _ = target_ce(model, xtr, ytr, t)
    post_target, _ = target_ce(model, xev, yev, t)
    post_val = val_ce(model, dev)
    l_clean_post = logits_of(model, xclean)
    l_none_post = logits_of(model, xnone)
    rows_post = model.code_table.sign_patterns().clone()
    changed_rows = [i for i in range(rows_pre.shape[0]) if not torch.equal(rows_pre[i], rows_post[i])]
    eff_bits = int((rows_pre[t, :used] != rows_post[t, :used]).sum().item())

    print(f"\n  编辑后: 训练窗口目标 loss={post_tr:.4f}  留出目标 loss={post_target:.4f}  "
          f"全局 val={post_val:.4f}")
    print(f"          符号模式改变的 token 行: {changed_rows}  （应只有 {t}）")
    print(f"          有效码位翻转: {eff_bits} / {used}")
    print(f"  blast radius:")
    print(f"      不含 {args.word} 的 batch logits max|差| = "
          f"{float((l_none_post - l_none_pre).abs().max()):.6f}  （应 = 0）")
    dd = (l_clean_post - l_clean_pre).abs().max(dim=-1).values
    print(f"      含 {args.word} 的 batch（{n_clean_t} 处出现）中 "
          f"{int((dd > 1e-4).sum())} / {dd.numel()} 个位置变了")

    with torch.no_grad():
        shadow.copy_(orig)
    model.code_table.refresh_codes()
    rb = float((logits_of(model, xclean) - l_clean_pre).abs().max())
    print(f"\n  bit-exact 回滚: logits max|差| = {rb:.6f}  （应 = 0）")
    print(f"  总用时 {(time.time() - t0) / 60:.1f} 分钟")

    summary = {
        "word": args.word, "token_id": t, "k_basis": k, "param_bits": P,
        "effective_bits_per_token": used, "dead_columns": P - used,
        "before": {"train_target_loss": pre_tr, "heldout_target_loss": pre_target,
                   "val_loss": pre_val},
        "after": {"train_target_loss": post_tr, "heldout_target_loss": post_target,
                  "val_loss": post_val},
        "single_bit_flip_target_delta": bit_effect,
        "all_flip_target_delta": round(allflip - pre_target, 4),
        "changed_token_rows": changed_rows, "effective_bits_flipped": eff_bits,
        "logits_diff_when_absent": float((l_none_post - l_none_pre).abs().max()),
        "positions_changed_when_present": int((dd > 1e-4).sum()),
        "positions_total": int(dd.numel()),
        "rollback_logits_err": rb,
    }
    (OUT / "edit_demo.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  汇总 -> {OUT / 'edit_demo.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
