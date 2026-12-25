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

python -m cabinet_bnn.paths                      # check path resolution
python scripts/selftest_attention.py             # 4 regression suites, all should pass
python scripts/selftest_moe_ffn.py
python scripts/selftest_hotswap.py               # parameter hot update (CPU, seconds)
```

Full pipeline: [ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Code-Addressed Retrieval Attention (CARA)

CARA (`ATTN_NATIVE="CARA"`) is an optional attention layer whose keys come from token codes
instead of learned key projections (no `W_K / W_V / W_O`; queries use `W_Q`, values are hidden-state
head slices). It is maintained as a standalone package/repository:
[Sauomore/CARA-Attention](https://github.com/Sauomore/CARA-Attention). Install it before using CARA:

```bash
pip install "cara-attention @ git+https://github.com/Sauomore/CARA-Attention.git"
# or, from a local checkout:
pip install -e /path/to/CARA-Attention
```

`cabinet_bnn/bnn/attention.py` instantiates `cara_attention.CaraAttention` for CARA layers; the
`blocks.N.attn.*` state-dict keys are unchanged, so existing CARA checkpoints load as-is. Other
modes (standard MHA, B/C, code-generation attention) do not require the package. Architecture,
switches, results and limitations are documented in the
[CARA-Attention README](https://github.com/Sauomore/CARA-Attention#readme).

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


### Closing

Thank you very much for reading this far. As an ordinary student I know where the limits
of my ability lie, and I keep pushing them outward. **Cabinet-BNN** is, more than anything,
an exploration and a validation of one alternative route toward intelligence. At least for
the current version, it does not constitute any practically meaningful solution — whether
judged academically or from an engineering standpoint. It is simply the product of a
sudden impulse of mine, carried with the help of AI to an engineering height I could not
have reached on my own; given my present ability, I cannot take full responsibility for
all of its contents. In any case, thank you for reading this far.

> If you find problems after actually using it, you are welcome to give feedback and open
> issues. You can also reach me by email at (1928258545@qq.com).
