# -*- coding: utf-8 -*-
"""
参数热更新端到端演示（真实 k=64 r=8 模型，GPU）。

模型：results/adapt_k64r8/backbone_code_k64r8/final.pt
      —— 10,000 步 / 20.48 M token 的 code+identity 基座（val A 6.1149，域 B 6.0505）
外加：results/adapt_k64r8/arm_code_table/final.pt
      —— 同一基座上只训 param_shadow 的 belle 指令域表（1500 步；② 记录 6.1406 / 5.9025）

演示：
  ① 热注册 + 热切换：load_checkpoint("instruct", arm) → activate("instruct")
  ② 热回滚：activate("base") → 两域 val 回初始、固定 batch logits 逐位相同
  ③ 单 token 热编辑：对「北京」(id 2419) 翻转 1 个码位（bit 9）→ 只改这一行；
     不含它的 batch logits 逐位不变，含它的 batch 中部分位置改变
  ④ 延迟：activate / flip_bits 单次毫秒数

输出：results/hot_update_demo.json
"""
from __future__ import annotations

import importlib.util
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from cabinet_bnn.bnn.hotswap import CodeTableStore

OUT = ROOT / "results"
BACKBONE = OUT / "adapt_k64r8" / "backbone_code_k64r8" / "final.pt"
ARM = OUT / "adapt_k64r8" / "arm_code_table" / "final.pt"
DOMAIN_A = ROOT / "data" / "corpus_mixed"
DOMAIN_B = ROOT / "data" / "domain_instruct"


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=Path, default=BACKBONE)
    ap.add_argument("--arm", type=Path, default=ARM)
    ap.add_argument("--out", type=Path, default=OUT / "hot_update_demo.json")
    args = ap.parse_args()
    backbone, arm = args.backbone, args.arm
    t_start = time.time()
    adapt = _load("43_adapt_compare.py", "adapt43")
    edit = _load("44_token_edit_demo.py", "edit44")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not backbone.exists() or not arm.exists():
        raise SystemExit(f"缺少模型：{backbone} / {arm}")

    model, ck = adapt.build_from_ckpt(backbone, DOMAIN_A, dev)
    model.eval()
    store = CodeTableStore(model)
    bs = int(ck.get("args", {}).get("batch_size", 8))
    print(f"  基座已载入  step={ck.get('step')}  val={ck.get('val_loss'):.4f}  "
          f"k_basis={store.k_basis}  param_bits={store.param_bits}  有效位={store.effective_bits}")
    print(f"  param_shadow: {tuple(model.code_table.param_shadow.shape)} fp32 = {store.n_tokens * store.param_bits * 4:,} bytes")

    # ---------------------------------------------------------------- 基线
    t0 = time.time()
    a0 = adapt.val_loss(model, DOMAIN_A / "val.bin", dev, bs=bs)
    b0 = adapt.val_loss(model, DOMAIN_B / "val.bin", dev, bs=bs)
    print(f"\n  [base]      A(corpus_mixed) {a0:.4f}   B(domain_instruct) {b0:.4f}   ({time.time()-t0:.1f}s)")

    # 固定 batch（用于逐位比较）
    import numpy as np
    arr = np.memmap(DOMAIN_A / "val.bin", dtype=np.uint16, mode="r")
    ix = np.random.default_rng(777).integers(0, len(arr) - 257, size=8)
    xb = torch.from_numpy(np.stack([np.asarray(arr[i:i + 256], dtype=np.int64) for i in ix])).to(dev)

    def logits_now(x):
        model.eval()
        with torch.no_grad():
            return edit.logits_of(model, x)

    L0 = logits_now(xb)

    # ---------------------------------------------------------------- ① 热注册 / 热切换
    arm_ck = torch.load(str(arm), map_location="cpu", weights_only=False)
    arm_t = arm_ck["model"]["code_table.param_shadow"].detach().float().cpu().clone()
    dinfo = store.load_checkpoint("instruct", arm, note="belle 指令域码表（② 的 code_table 臂，1500 步）")
    same = bool(torch.equal(store._snapshots["instruct"], arm_t))
    print(f"\n  load_checkpoint('instruct') → {dinfo['bytes']:,} bytes；与 arm ckpt 的张量逐位相同: {same}")

    # 延迟：交替激活 base / instruct，各 10 次
    lat = {"base": [], "instruct": []}
    with torch.no_grad():
        for _ in range(10):
            for nm in ("instruct", "base"):
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                store.activate(nm)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                lat[nm].append((time.perf_counter() - t1) * 1000.0)

    # 正式切到 instruct
    r_act = store.activate("instruct")
    t0 = time.time()
    a1 = adapt.val_loss(model, DOMAIN_A / "val.bin", dev, bs=bs)
    b1 = adapt.val_loss(model, DOMAIN_B / "val.bin", dev, bs=bs)
    print(f"  [instruct]  A {a1:.4f}   B {b1:.4f}   {time.time()-t0:.1f}s   "
          f"（ΔA {a1-a0:+.4f} / ΔB {b1-b0:+.4f}）")

    # ---------------------------------------------------------------- ② 热回滚
    r_reset = store.activate("base")
    a2 = adapt.val_loss(model, DOMAIN_A / "val.bin", dev, bs=bs)
    b2 = adapt.val_loss(model, DOMAIN_B / "val.bin", dev, bs=bs)
    L_reset = logits_now(xb)
    diff_reset = float((L_reset - L0).abs().max().item())
    print(f"  [回滚 base] A {a2:.4f}   B {b2:.4f}   固定 batch logits max|Δ| = {diff_reset:.6g}")
    print(f"  回滚后两域 val 与初始一致: {abs(a2-a0) < 1e-9 and abs(b2-b0) < 1e-9}；logits 逐位相同: {torch.equal(L_reset, L0)}")

    # ---------------------------------------------------------------- ③ 单 token 热编辑
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(DOMAIN_A / "tokenizer.json"))
    word = "北京"
    t = int(tok.encode(word).ids[0])
    xpos, ypos = edit.sample_windows(dev, 8, require_token=t, seed=5)
    xneg, _ = edit.sample_windows(dev, 8, seed=5)
    xneg[xneg == t] = 0
    xev, yev = edit.sample_windows(dev, 32, require_token=t, seed=99)

    shadow = model.code_table.param_shadow
    pre_rows = shadow.detach().clone()
    ce_before, npos = edit.target_ce(model, xev, yev, t)
    Lpos0 = logits_now(xpos)
    Lneg0 = logits_now(xneg)

    bit = 9
    r_flip = store.flip_bits(t, [bit])
    changed = (shadow.detach() != pre_rows)
    rows = changed.any(dim=1).nonzero().flatten().tolist()
    ce_after, _ = edit.target_ce(model, xev, yev, t)
    Lpos1 = logits_now(xpos)
    Lneg1 = logits_now(xneg)
    neg_diff = float((Lneg1 - Lneg0).abs().max().item())
    pos_changed = int((Lpos1 - Lpos0).abs().max(dim=-1).values.gt(0).sum().item())
    pos_total = int(Lpos1.shape[0] * Lpos1.shape[1])
    print(f"\n  flip_bits(token={t} {word!r}, bit {bit}) → version {r_flip['version']}, {r_flip['ms']} ms")
    print(f"    改动的行: {rows}（应只有 {t}）；改动个数 {int(changed.sum())}（应为 1）")
    print(f"    留出窗口目标 loss（32 窗 / {npos} 个位置）: {ce_before:.4f} → {ce_after:.4f}  (Δ{ce_after-ce_before:+.4f})")
    print(f"    不含 {word} 的 8 窗×256: logits max|Δ| = {neg_diff:.6g}")
    print(f"    含 {word} 的 8 窗×256: 变化位置 {pos_changed}/{pos_total}")

    # 热回滚编辑
    store.activate("base")
    L_back = logits_now(xb)
    ce_back, _ = edit.target_ce(model, xev, yev, t)
    print(f"    回滚后：固定 batch logits 逐位相同 {torch.equal(L_back, L0)}；"
          f"目标 loss 回到 {ce_back:.4f}（Δ{ce_back-ce_before:+.6f}）")

    # ---------------------------------------------------------------- 汇总
    flips = []
    with torch.no_grad():
        for j in range(4):
            torch.cuda.synchronize() if dev.type == "cuda" else None
            t1 = time.perf_counter()
            store.flip_bits(t, [j])
            torch.cuda.synchronize() if dev.type == "cuda" else None
            flips.append((time.perf_counter() - t1) * 1000.0)
            store.flip_bits(t, [j])      # 翻回去
    store.activate("base")

    def stats(xs):
        return {"median_ms": round(statistics.median(xs), 3), "min_ms": round(min(xs), 3),
                "max_ms": round(max(xs), 3), "n": len(xs)}

    result = {
        "backbone": str(backbone), "arm_ckpt": str(arm), "device": str(dev),
        "k_basis": store.k_basis, "param_bits": store.param_bits,
        "effective_bits": store.effective_bits,
        "param_shadow_bytes": store.n_tokens * store.param_bits * 4,
        "val_protocol": {"data": "corpus_mixed / domain_instruct val.bin", "batch_size": bs, "n_batches": 20, "rng_seed": 1234},
        "domain_a_corpus_mixed": {"base": round(a0, 4), "after_activate_instruct": round(a1, 4), "after_rollback": round(a2, 4)},
        "domain_b_domain_instruct": {"base": round(b0, 4), "after_activate_instruct": round(b1, 4), "after_rollback": round(b2, 4)},
        "delta_b_after_activate": round(b1 - b0, 4),
        "delta_a_after_activate": round(a1 - a0, 4),
        "rollback_logits_bit_exact": bool(torch.equal(L_reset, L0)),
        "rollback_logits_max_abs_diff": diff_reset,
        "snapshot_equals_arm_ckpt": same,
        "activate_latency": {"instruct": stats(lat["instruct"]), "base": stats(lat["base"])},
        "flip_latency": stats(flips),
        "token_edit": {
            "word": word, "token_id": t, "bit": bit,
            "changed_rows": rows, "changed_values": int(changed.sum()),
            "heldout_target_ce_before": round(ce_before, 4), "heldout_target_ce_after": round(ce_after, 4),
            "heldout_target_delta": round(ce_after - ce_before, 4),
            "heldout_positions": npos,
            "logits_max_diff_absent": neg_diff,
            "positions_changed_present": pos_changed, "positions_total_present": pos_total,
            "rollback_logits_bit_exact": bool(torch.equal(L_back, L0)),
            "rollback_target_ce": round(ce_back, 4),
        },
        "elapsed_s": round(time.time() - t_start, 1),
    }
    outp = args.out
    outp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("  热更新演示汇总")
    print("=" * 72)
    print(f"  param_shadow 大小: {result['param_shadow_bytes']:,} bytes (32000×64 fp32)")
    print(f"  activate(instruct) 延迟中位数: {result['activate_latency']['instruct']['median_ms']} ms")
    print(f"  flip_bits 延迟中位数: {result['flip_latency']['median_ms']} ms")
    print(f"  切到 instruct：A {a0:.4f}→{a1:.4f}，B {b0:.4f}→{b1:.4f}")
    print(f"  回滚：A {a2:.4f}，B {b2:.4f}；logits 逐位相同 {result['rollback_logits_bit_exact']}")
    print(f"  单 token 翻转 1 位：目标 loss {ce_before:.4f}→{ce_after:.4f}；不含该词的 logits Δ={neg_diff}")
    print(f"\n  -> {outp}   （总用时 {result['elapsed_s']}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
