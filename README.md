# Cabinet-BNN

**English** ｜ [中文](README.zh.md)

> A small language model whose per-token weights are generated from a **compact per-token
> code** (64 signed bits in the current config) instead of being looked up from a global
> weight tensor.
>
> ⚠️ **Audit 2026-12-21 — read this first.** The "binary-activation + semantic hash" framing
> belongs to the original design, not to the headline runs: the k=8→64 sweep, ② and the
> hot-update numbers were measured with **soft code bits + continuous activations**.
> A clean 2×2 shows the **±1 code bits are cheap** (+0.0015 nats at k=8) and the **output
> binary activation** is the expensive part (≈ +0.28–0.40 nats); the hash segment in the LM
> is a random sign mask (gauge), not HSH-64. With true ±1 code bits at k=64: val **6.2740**
> (soft 6.1149 / dense 6.2010) and ② is **not met** (67% / 80%) — see
> [RESULTS → Audit](docs/RESULTS.md).

> **Latest (2026-12-25):** CARA attention now lives in its own repository/package
> [Sauomore/CARA-Attention](https://github.com/Sauomore/CARA-Attention), and a soft→hard warm start
> closes CARA's hard-code gap to a tie — see [CARA](#code-addressed-retrieval-attention-cara) below.

### What this is

This repository explores one question:

> **Can a token's weight matrix be *generated from* a compact discrete code, instead of
> being looked up from a global weight tensor?**

Concretely, each token `t` has a **128-bit weight code**:

```
hash segment (64 bit)  =  feat(4) + sim(52) + abs(8)      ← the HSH-64 retrieval code
param segment (64 bit) =  per-token information code      ← introduced by this project
```

and its weight matrix is assembled from shared basis matrices:

```
s_j(t) = mask_j(hash_t) · p_t[j]                 (+1 / −1)
W_t    = Σ_j s_j(t) · (U_j V_jᵀ)                 shared low-rank basis
y      = sign(W_t x) · scale                     binary activation + STE
```

The `hash` segment comes from [HSH-64](https://github.com/Sauomore/Cabinet_hsh64) (the
author's previous work): it maps embeddings to a 64-bit code where **Hamming distance
≈ semantic distance**, queryable in one `popcnt`.


### At a glance

| component | state |
|---|---|
| HSH-64 codec + greedy bit-flip post-processing | ✅ verified against the paper (Recall@10 0.7426) |
| Causal attention + RoPE + KV cache | ✅ regression-tested |
| CARA attention (code-keyed, no `W_K/W_V/W_O`; optional) | ✅ implemented & extracted to [Sauomore/CARA-Attention](https://github.com/Sauomore/CARA-Attention) — soft codes: **6.6362** vs MHA 6.8960 at −5.95M params (3-seed mean 6.6369); hard codes: worse from scratch, tie after soft→hard warm start — see below |
| Code-generated FFN, low-rank and memory-efficient | ✅ regression-tested |
| Bidirectional attention relation gate | ✅ implemented — ❌ **measured to have a negative effect on the overall experimental results** |
| MoE-style sparse FFN, code-driven routing | ✅ implemented and tested — ⬜ fair comparison pending |
| Code-as-index geometry transfer | ✅ verified with no training needed |
| Language model (41.6 M) | ✅ val_loss 3.0111 / ppl 20.3 |
| BNN mechanism wired into the trained LM | ◐ **mixed — see Audit 2026-12-21** — soft-code k64 r8: 10k-step val 6.1149 (dense 6.2010), ② 98% of LoRA r16's gain, but the table is 8.19 MB fp32 and the code bits are continuous. With true ±1 code bits (CODE=sign, ACT=identity): val **6.2740**, ② **67% / 80%** — see [RESULTS](docs/RESULTS.md) |
| Parameter hot update (runtime) | ✅ implemented — `CodeTableStore` (`cabinet_bnn/bnn/hotswap.py`): code-table hot switch **2.27 ms**, single-token bit flip **0.47 ms**, bit-exact rollback; HTTP API in `31_serve_chat.py`; only `param_shadow` is hot-swappable — see RESULTS |

**Documents**

| | |
|---|---|
| **[Results & Findings](docs/RESULTS.md)** | every measured number, including negative results |
| **[Design & Research Direction](docs/DESIGN.md)** | the idea, what constrains it, the open problem |
| **[Architecture & Reproduction](docs/ARCHITECTURE.md)** | layout, install, full pipeline |
| **[Testing, Status & Known Issues](docs/TESTING.md)** | the test suites, the goals reached and those not reached |

> ⚠️ **Two things this project does *not* claim**, both measured:
> the bidirectional relation gate makes the language model **worse**, and the
> zero forgetting from per-domain code tables comes from **physical isolation**,
> not from a new mechanism. See
> [RESULTS.md](docs/RESULTS.md) for the controlled comparisons.

### Why

| Goal | Status |
|---|---|
| **Lower cost** — binary activations, low-rank generated weights | Measured — see [RESULTS.md](docs/RESULTS.md) |
| **Editable parameters** — flip one bit to change weights; each domain keeps its own code table | Demonstrated — runtime hot switch / hot bit flip / bit-exact rollback (see RESULTS) |

> What actually matters for continual learning is the **locality** of updates — see
> [Design & Research Direction](docs/DESIGN.md).

### Quick start

```bash
git clone https://github.com/Sauomore/Cabinet_BNN.git
cd Cabinet_BNN
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install "cara-attention @ git+https://github.com/Sauomore/CARA-Attention.git"  # optional: CARA only

python -m cabinet_bnn.paths                      # check path resolution
python scripts/selftest_attention.py             # 4 regression suites, all should pass
python scripts/selftest_moe_ffn.py
python scripts/selftest_hotswap.py               # parameter hot update (CPU, seconds)
python scripts/selftest_attn_cara_v3.py          # CARA v3 (requires the optional package above)
```

Full pipeline: [ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Code-Addressed Retrieval Attention (CARA)

CARA (`ATTN_NATIVE="CARA"`) is an optional attention layer whose **keys are token codes** instead of
learned key projections. There are no global `W_K / W_V / W_O` matrices: queries come from a shared
`W_Q` (or the token's own code in `static` mode), values are hidden-state head slices, and the layer
can add a per-head output gate, low-rank context keys, ALiBi / learnable relative-position biases and
low-rank V/O adapters. It lives in its own repository/package:
[Sauomore/CARA-Attention](https://github.com/Sauomore/CARA-Attention). Install it before using CARA:

```bash
pip install "cara-attention @ git+https://github.com/Sauomore/CARA-Attention.git"
# or, from a local checkout:
pip install -e /path/to/CARA-Attention
```

`cabinet_bnn/bnn/attention.py` keeps the `ATTN_CARA_*` / `ATTN_NATIVE_TEMP` globals with their old
names and defaults; `make_cara_attention()` maps them explicitly to `CaraAttention` arguments.
`CodeTransformerBlock` instantiates `cara_attention.CaraAttention` directly when
`ATTN_NATIVE="CARA"`. The submodule is still `blocks[i].attn`, so `blocks.N.attn.*` state-dict keys
are unchanged and existing CARA checkpoints load with `strict=True`. Other modes (standard MHA, B/C,
code-generation attention) do not require the package.

A paper-format technical report (abstract, method, ablations, negative results, limitations; no
author byline) is available in two language editions:
[English edition (PDF)](https://github.com/Sauomore/CARA-Attention/blob/main/paper/CARA_Technical_Report.pdf) ·
[中文版 (PDF)](https://github.com/Sauomore/CARA-Attention/blob/main/paper/CARA_Technical_Report.zh.pdf).
LaTeX sources and the entry-by-entry
[reference-verification checklist](https://github.com/Sauomore/CARA-Attention/blob/main/paper/REFERENCES.md)
are in the `paper/` directory.

**Results** (validation loss, nats/token; base model `d=512`, 8 layers, 8 heads, 5000 steps, seed 2024
unless noted; full detail in
[CARA-Attention → Results](https://github.com/Sauomore/CARA-Attention/blob/main/docs/RESULTS.md)):

| Setting | MHA | CARA full stack | Δ (CARA − MHA) |
|---|---:|---:|---:|
| Soft codes, `identity/identity` | 6.8960 (40.48M params) | **6.6362** (34.53M params) | **−0.2598** |
| Soft codes, seed 2025 / 2026 | 6.9004 / not run | 6.6521 / 6.6225 | −0.2483 / — |
| Hard codes from scratch, `ACT=sign, CODE=sign` | **7.2864** | 7.3546 | +0.0682 (worse) |
| Warm start, `ACT=sign, CODE=identity` (seed 2024) | 6.6246 | 6.6336 | +0.0090 |
| Warm start, `ACT=sign, CODE=sign` (seed 2024) | 6.6569 | **6.6544** | −0.0026 |
| Warm start, `ACT=sign, CODE=sign` (seed 2025) | **6.6636** | 6.6774 | +0.0138 |

CARA full stack = `param` keys + `relpos` + `gate=0.1` + `key_ctx` (rank 8) + V/O adapters
(rank 16): **34,529,984** parameters vs **40,477,184** for MHA (−5.95M, −14.7%). Soft-code CARA:
3-seed mean **6.6369 ± 0.0148**. Fully hard warm start: two-seed mean CARA **6.6659** vs MHA
**6.6603** (CARA +0.0056 nats; practically a tie, MHA marginally ahead). **The −0.26 nats soft-code
advantage does not transfer to hard binary codes**: from scratch CARA is worse, and warm start only
reaches parity (while keeping the parameter advantage). Raw CARA v1 without position priors is far
behind MHA (7.3124 vs 6.8960); learnable relative-position tables / ALiBi priors are essential.

### Acknowledgements

Built on **HSH-64** by the same author —
[github.com/Sauomore/Cabinet_hsh64](https://github.com/Sauomore/Cabinet_hsh64).
The structured bit layout (`feat4 + sim52 + abs8`), the Deep Hash projection head, the
recall-oriented greedy bit-flip algorithm and the codec semantics are from that work; this
repository extends the code from a *read-only retrieval key* to a *writable per-token
parameter carrier*.

The greedy bit-flipping optimisation is closely related to
[Greedy Hash (NeurIPS 2018)](https://proceedings.neurips.cc/paper_files/paper/2018/file/13f3cf8c531952d72e5847c4183e6910-Paper.pdf).

### License

MIT — see [LICENSE](LICENSE).
