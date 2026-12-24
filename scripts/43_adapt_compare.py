# -*- coding: utf-8 -*-
"""
② 号实验：同一份 code 基座，比较「码表适应」与「LoRA 适配」。

DESIGN.md 指定的判定实验。要点（避免混淆变量）：
    两臂从【同一份】基座出发，只改适配机制，不换基座；
    数据、步数、学习率、批量、种子全部相同。

    臂 A  码表：只训 code_table.param_shadow，部署产物 = 32000×64 bit = 250 KB
    臂 B  LoRA：只训 wq/wk/wv/wo/w1/w2 的低秩增量（r=16）
    臂 C  全量微调（参照上界，可选）

指标：
    新域 ppl（data/domain_instruct 的 val）   ← 适应得怎么样
    旧域 ppl（data/corpus_mixed 的 val）      ← 遗忘/保留
    可训练参数、部署产物大小

用法：
    python scripts/43_adapt_compare.py                 # 全流程（基座不存在则先训）
    python scripts/43_adapt_compare.py --skip-train    # 只重跑评估
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from cabinet_bnn.bnn.attention import build_transformer          # noqa: E402
from cabinet_bnn.bnn import model as bnn_model                   # noqa: E402
from cabinet_bnn.bnn import quant as bnn_quant                   # noqa: E402
from cabinet_bnn.bnn.lora import inject_lora                     # noqa: E402
from cabinet_bnn.bnn.quant import inject_ternary                 # noqa: E402

PY = sys.executable
OUT = ROOT / "results" / "adapt"
DOMAIN_A = ROOT / "data" / "corpus_mixed"
DOMAIN_B = ROOT / "data" / "domain_instruct"

BACKBONE_STEPS = 10000
ADAPT_STEPS = 1500
ADAPT_LR = 1e-3
CTX = 256
SEED = 2024


# ---------------------------------------------------------------- 评估
def build_from_ckpt(ckpt_path: Path, data_dir: Path, device):
    """按 checkpoint 里记录的 args 重建模型（act_mode / quant / lora 都要还原）。"""
    stats = json.loads((data_dir / "data_stats.json").read_text(encoding="utf-8"))
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args", {})

    bnn_model.ACT_MODE = a.get("act_mode", "sign")
    # 旧 ckpt 没有 code_mode：历史行为是「码位跟随 act_mode」
    bnn_model.CODE_MODE = a.get("code_mode", a.get("act_mode", "sign"))
    from cabinet_bnn.bnn import attention as bnn_attn
    bnn_attn.REL_BIAS_KIND = a.get("attn_rel_bias", "none")
    bnn_attn.REL_BIAS_INIT = float(a.get("rel_bias_init", 0.1))
    bnn_attn.ATTN_CODE_ON = bool(a.get("attn_code", False))
    bnn_attn.ATTN_CODE_RANK = int(a.get("attn_code_rank", 32))
    bnn_attn.ATTN_NATIVE = a.get("attn_native", "none")
    bnn_attn.ATTN_NATIVE_TOPK = int(a.get("attn_native_topk", 16))
    bnn_attn.ATTN_NATIVE_TEMP = float(a.get("attn_native_temp", 4.0))
    bnn_attn.ATTN_CARA_KEYS = a.get("attn_cara_keys", "mix")
    bnn_attn.ATTN_CARA_ALIBI = a.get("attn_cara_alibi", "off")
    bnn_attn.ATTN_CARA_ALIBI_M0 = float(a.get("attn_cara_alibi_m0", 0.30))
    bnn_attn.ATTN_CARA_ALIBI_RATIO = float(a.get("attn_cara_alibi_ratio", 0.65))
    bnn_attn.ATTN_CARA_GATE = float(a.get("attn_cara_gate", 0.0))
    bnn_attn.ATTN_CARA_KEY_CTX = bool(a.get("attn_cara_key_ctx", False))
    bnn_attn.ATTN_CARA_KEY_RANK = int(a.get("attn_cara_key_rank", 8))
    bnn_attn.ATTN_CARA_KEY_GAMMA = float(a.get("attn_cara_key_gamma", 0.05))
    bnn_attn.ATTN_CARA_RELPOS = bool(a.get("attn_cara_relpos", False))
    bnn_attn.ATTN_CARA_RELPOS_MAX = int(a.get("attn_cara_relpos_max", 256))
    bnn_attn.ATTN_CARA_RELPOS_INIT = a.get("attn_cara_relpos_init", "alibi")
    bnn_attn.ATTN_CARA_VO_RANK = int(a.get("attn_cara_vo_rank", 0))
    bnn_quant.WEIGHT_QAT = False

    model = build_transformer(
        vocab_size=stats["vocab_size"], n_words=stats["vocab_size"],
        preset=a.get("preset", "nano"), max_len=CTX,
        ffn_mode=a.get("ffn_mode", "global"),
        k_basis=a.get("k_basis", 8), rank=a.get("rank", 32),
        relation_gate=bool(a.get("relation_gate", False)),
        head_mode=a.get("head_mode", "linear"),
    ).to(device)

    if a.get("weight_quant", "none") == "ternary":
        bnn_quant.WEIGHT_QAT = True
        inject_ternary(model, verbose=False)
    if int(a.get("lora_rank", 0) or 0) > 0:
        inject_lora(model, rank=int(a["lora_rank"]),
                    alpha=a.get("lora_alpha"), verbose=False)

    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


@torch.no_grad()
def val_loss(model, path: Path, device, bs: int = 16, n_batches: int = 20) -> float:
    """与 scripts/08_train_lm.py 的 evaluate 同一协议：rng seed 1234，20 个 batch。

    协议必须和训练日志里的 [eval] 行一致，否则文档里的数字对不上。
    batch 大小沿用 ckpt 自己的 args.batch_size。
    """
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(1234)
    losses = []
    model.eval()
    for _ in range(n_batches):
        ix = rng.integers(0, len(arr) - CTX - 1, size=bs)
        x = np.stack([np.asarray(arr[i: i + CTX], dtype=np.int64) for i in ix])
        y = np.stack([np.asarray(arr[i + 1: i + CTX + 1], dtype=np.int64) for i in ix])
        xt = torch.from_numpy(x).to(device)
        yt = torch.from_numpy(y).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits, _ = model(xt)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yt.reshape(-1))
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def eval_ckpt(ckpt: Path, device) -> dict:
    """在旧域 A 与新域 B 上各评一次。"""
    out = {}
    for tag, data_dir in (("domain_a", DOMAIN_A), ("domain_b", DOMAIN_B)):
        model, ck = build_from_ckpt(ckpt, data_dir, device)
        bs = int(ck.get("args", {}).get("batch_size", 16))
        vl = val_loss(model, data_dir / "val.bin", device, bs=bs)
        out[tag] = {"val_loss": round(vl, 4), "ppl": round(math.exp(min(vl, 20)), 2)}
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- 训练
def run_trainer(tag: str, out_dir: Path, extra: list[str], steps: int,
                data_dir: Path, lr: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, "-u", str(ROOT / "scripts/08_train_lm.py"),
        "--data-dir", str(data_dir),
        "--preset", "base", "--ctx", str(CTX),
        "--batch-size", "8", "--grad-accum", "1",
        "--max-steps", str(steps), "--warmup", "100",
        "--lr", str(lr), "--min-lr", str(lr / 10),
        "--weight-decay", "0.1", "--grad-clip", "1.0", "--seed", str(SEED),
        "--eval-every", "500", "--log-every", "500", "--save-every", "999999",
        "--device", "cuda", "--dtype", "fp16",
        "--out-dir", str(out_dir),
        *extra,
    ]
    t0 = time.time()
    print(f"[{tag}] 启动 ({steps} 步, lr={lr:g})", flush=True)
    with open(out_dir / "train.log", "w", encoding="utf-8", errors="replace") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if re.search(r"适配|LoRA|量化|可训练|参数量", line):
                print(f"    [{tag}] {line.strip()[:120]}", flush=True)
            m = re.search(r"\[eval\] step (\d+)\s+val_loss ([\d.]+)", line)
            if m:
                print(f"    [{tag}] step {m.group(1):>5}  val {m.group(2)}", flush=True)
            elif "Traceback" in line:
                print(f"    [{tag}] !! {line.rstrip()[:140]}", flush=True)
        p.wait()
    print(f"[{tag}] 结束 rc={p.returncode} {(time.time() - t0) / 60:.1f} 分钟", flush=True)
    if p.returncode != 0:
        raise SystemExit(f"{tag} 训练失败")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--backbone-steps", type=int, default=BACKBONE_STEPS)
    ap.add_argument("--adapt-steps", type=int, default=ADAPT_STEPS)
    ap.add_argument("--adapt-lr", type=float, default=ADAPT_LR)
    ap.add_argument("--fullft", action="store_true", help="加跑全量微调参照")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = OUT / "backbone_code" / "final.pt"
    arms = {
        "code_table": OUT / "arm_code_table" / "final.pt",
        "lora_r16": OUT / "arm_lora_r16" / "final.pt",
    }
    if args.fullft:
        arms["full_ft"] = OUT / "arm_full_ft" / "final.pt"

    if not args.skip_train:
        if not backbone.exists():
            run_trainer("backbone_code", OUT / "backbone_code",
                        ["--ffn-mode", "code", "--act-mode", "identity",
                         "--k-basis", "8", "--rank", "32"],
                        args.backbone_steps, DOMAIN_A, 3e-4)
        else:
            print(f"[backbone] 已存在 {backbone}", flush=True)

        run_trainer("code_table", OUT / "arm_code_table",
                    ["--ffn-mode", "code", "--act-mode", "identity",
                     "--k-basis", "8", "--rank", "32",
                     "--init-from", str(backbone),
                     "--freeze-base", "--adapt-code-table"],
                    args.adapt_steps, DOMAIN_B, args.adapt_lr)

        run_trainer("lora_r16", OUT / "arm_lora_r16",
                    ["--ffn-mode", "code", "--act-mode", "identity",
                     "--k-basis", "8", "--rank", "32",
                     "--init-from", str(backbone),
                     "--freeze-base", "--lora-rank", "16"],
                    args.adapt_steps, DOMAIN_B, args.adapt_lr)

        if args.fullft:
            run_trainer("full_ft", OUT / "arm_full_ft",
                        ["--ffn-mode", "code", "--act-mode", "identity",
                         "--k-basis", "8", "--rank", "32",
                         "--init-from", str(backbone)],
                        args.adapt_steps, DOMAIN_B, 3e-4)

    # ---- 评估 ----
    print("\n" + "=" * 78)
    print("  比较：新域适应（domain_b ppl）与旧域保留（domain_a ppl）")
    print("=" * 78)
    rows = {"backbone": eval_ckpt(backbone, device)}
    for name, path in arms.items():
        if path.exists():
            rows[name] = eval_ckpt(path, device)
    for k, v in rows.items():
        print(f"  {k:<14} A: {v['domain_a']['val_loss']:.4f} ({v['domain_a']['ppl']:.1f})"
              f"   B: {v['domain_b']['val_loss']:.4f} ({v['domain_b']['ppl']:.1f})")

    # 存储与可训练参数（部署产物大小，不是训练时的影子/优化器状态）
    meta = {"note": "deployable artifact sizes; code table stores 32000 x 64 bits "
                    "at deploy time (training uses a float shadow)"}
    meta["code_table_kb"] = round(32000 * 64 / 8 / 1024, 1)
    m = build_transformer(vocab_size=32000, n_words=32000, preset="base",
                          max_len=CTX, ffn_mode="code", k_basis=8, rank=32)
    n_lora = inject_lora(m, rank=16, verbose=False)
    meta["lora_r16_params"] = n_lora
    meta["lora_r16_kb_fp16"] = round(n_lora * 2 / 1024, 1)
    meta["lora_r16_kb_fp32"] = round(n_lora * 4 / 1024, 1)
    meta["full_ft_mb_fp16"] = round(m.n_params()["total"] * 2 / 1024 / 1024, 1)
    print(f"\n  存储：code table {meta['code_table_kb']} KB | "
          f"LoRA r16 {n_lora:,} 参数 = {meta['lora_r16_kb_fp16']} KB(fp16) / "
          f"{meta['lora_r16_kb_fp32']} KB(fp32) | "
          f"全量微调 {meta['full_ft_mb_fp16']} MB(fp16)")

    (OUT / "adapt_summary.json").write_text(
        json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n  汇总 -> {OUT / 'adapt_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
