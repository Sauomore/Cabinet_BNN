# Results & Findings

[← Back to README](../README.md) ｜ [中文](RESULTS.zh.md)

All numbers below were produced by the scripts in this repository and are
reproducible. They are the reason several design decisions were changed.


## ⚠️ Audit 2026-12-21 / 22 — what was actually measured

**Bottom line.** The headline k-sweep / ② / ③ / hot-update numbers came from a **soft-code
variant** (`ACT_MODE=identity, CODE_MODE=identity`): 64-dim continuous per-token gates and
continuous FFN activation. It is not the "±1 binary code + binary activation" design. After
separating the two switches and fixing a scale-order bug:

| ACT_MODE (output) | CODE_MODE (code bits) | val @ 5000 steps (k=8 r=32, lr 3e-4, seed 2024) |
|---|---|---|
| sign (±1) | sign (±1) — original BNN | 7.2969 |
| identity | sign (±1) | **6.8975** |
| sign (±1) | identity (soft) | 7.1761 |
| identity (soft) | identity (soft) — old "identity" arm | 6.8960 |
| dense `global` | — | 6.8637 |

(Effects: **output sign +0.28…+0.40 nats; code sign +0.0015 when the output is continuous**,
+0.1208 when the output is sign. The old "6% is the binary activation" claim came from a
confounded contrast: the old `--act-mode identity` also switched `ste_sign(param_shadow)` to
identity. Its conclusion survives — the expensive sign is the output one — but the code sign
is what makes the code a *code*: with `ACT=identity, CODE=sign` you keep ±1 code bits at
≈zero cost at k=8.)

**Fixes landed.** (a) `CODE_MODE` is independent of `ACT_MODE` (`--code-mode`, commit
`3bd1f4d`); loaders restore both from ckpt args (legacy ckpts: `code_mode := act_mode`).
(b) `scale` is applied **after** sign (`y = scale ⊙ sign(W_t x)`) — it used to multiply
before the sign, so in sign mode `sign(scale·y)=sign(scale)·sign(y)` and the magnitude was
dead (old sign ckpts had scale ≈ 1.0 all positive). The fix moves sign/sign from 7.2969 to
7.2864 — small. (c) `33_hot_update_demo.py` accepts `--backbone/--arm/--out`.

**Things that were wrong / over-claimed**

- the k64 r8 10k-step "headline" ckpt has `s = mask⊙p` with mean |s| = **0.017** (never ±1).
  Forcing the sign: val 6.1149 → **9.9582** (p only) / **9.4199** (output only) / **9.6150**
  (both). It relies entirely on continuous values.
- `hash_code` in the LM is a random 64-bit number per token; the mask is a pure **gauge**:
  replacing `p ← mask⊙p` and hash ← all-ones leaves `sign_patterns` and logits **bit-identical**
  (max|Δ| = 0). HSH-64 semantic codes are not wired into the LM.
- ② storage: "250 KB code table" was `32000×64/8` — hypothetical for soft-code models. The
  live adapted table is the **8.19 MB fp32** `param_shadow`; LoRA r=16 is 1.66 MB → the table
  was 4.9× *larger*, not 6.6× smaller. (250 KB is legitimate only for signed ±1 tables.)
- `param_code` is never refreshed during training (75.26 % agreement with `sign(param_shadow)`
  on the k64r8 ckpt). Diagnostics only; the forward never reads it.

**Post-fix measurements with true ±1 code bits (`CODE=sign, ACT=identity`)**

| model | setting | val @ 10k steps |
|---|---|---|
| `k64 r8` soft code (old headline) | ACT=identity, CODE=identity | 6.1149 |
| `k64 r8` ±1 code bits (new) | ACT=identity, CODE=sign | **6.2740** |
| dense `global` | — | 6.2010 |

→ at k=64 the ±1 code bits cost **+0.159 nats (≈2.6 % loss, ppl 451.8 → 530.6)** relative to
soft code; val is 1.18 % worse than dense (with +10 % params). At k=8 the code-sign cost was
≈0; the STE cost grows with k.

② re-run on the ±1-code backbone (same protocol, 1500 steps to belle instructions):
backbone A 6.2740 / B 6.1524 → code table ΔB **−0.0913** (A +0.0468); LoRA r16 **−0.1354**;
LoRA r2 **−0.1141** → code/r16 = **67.4 %**, code/r2 = **80.0 %**.
**② is not met with ±1 code bits** (98 % / 114–116 % belongs to the soft-code model whose
table is 8.19 MB fp32).

③ / hot update on the ±1-code model: `flip_bits(2419 北京, bit 9)` moves held-out target CE
6.1236 → 6.0607 (**−0.0629** nats); absent-token logits Δ = 0; rollback bit-exact.
`activate("instruct")` **1.14 ms**, `flip_bits` **0.37 ms** (medians).

**Still true:** the mechanism math (W_t = Σ s_j U_j V_jᵀ; fast path ≡ folded path); local /
reversible edits; the hot-update runtime; binary code bits are cheap at k=8; the output
binary activation is the expensive constraint (consistent with BitNet b1.58 keeping
activations continuous).

**Open:** closing the k=64 ±1-code gap (STE / schedule / init); whether ② can be recovered
under ±1 code; semantic HSH hash for the LM; restating storage.

**Evidence:** `results/audit_actmode_probe.json`, `results/code_parity/factorial2_summary.json`,
`results/code_parity/fixrun_summary.json`, `results/code_parity/k64_codesign_arms_summary.json`,
[hot_update_demo (soft code)](../results) and its re-run on the ±1-code model
(`E:\Cabinet-BNN-runs\hot_update_demo_codesign.json`). Raw runs: `E:\Cabinet-BNN-runs\k64r8_codesign_10k\`,
`k8_signsign_fixedscale_5k\`, `k64r8_codesign_arms\`, `results/code_parity/factorial2\`.



#### HSH-64 code reproduction (3,109 words, pure Hamming)

| | Recall@10 | pos-pair dist | separation |
|---|---|---|---|
| Before post-processing | 0.4988 | 19.28 bit | 11.45 bit |
| **After post-processing** | **0.7426** | **9.17 bit** | **16.91 bit** |
| Paper (h512) | 0.7404 | ≈8 | ≈18 |

Bucket structure: **3,075 semantic buckets for 3,109 words, largest bucket = 3**
(`abs` slot limit is 256) → the perfect hash holds with large margin.

> ⚠️ Configuration caveat: `bge-small` weights were unavailable for this test, so the student
> input is a PCA-512 truncation of `bge-large` — the same model used as teacher. This
> **favours the numbers**, so they are not directly comparable to the paper.

#### BNN ablations — **negative result, reported as such**

Two questions, both answered with measured numbers. Full report:
[`docs/EVALUATION_REPORT.md`](EVALUATION_REPORT.md).

**(a) Does the code-generated weight beat a plain global weight at equal parameter budget?**

| mode | params | val_loss | tok_acc |
|---|---|---|---|
| `shared` (global weights) | 524,629 | **3.973** | **0.3094** |
| `code` (code-generated) | 452,928 | 4.162 | 0.2587 |
| `token_embed` (classic per-token) | 510,357 | 4.783 | 0.2252 |

→ `code` **loses** to `shared`, but **beats** `token_embed`.
**Conclusion: per-token parameterisation gives no gain when parameter count is not the
bottleneck; its value lies in *editability*, not *expressiveness*.**

**(b) Does per-domain code swapping avoid forgetting?**

| method | own-domain acc | forgetting | rollback |
|---|---|---|---|
| `shared_ft` (sequential fine-tune) | 0.2875 | 0.0301 | — |
| `code_param` (code bits only) | 0.2862 | 0.0543 | inexact |
| **`code_swap` (per-domain code table)** | **0.3278** | **0.0000** | **exact** |
| `code_full` | 0.2591 | 0.0678 | inexact |
| `shared_joint` (upper bound) | 0.3264 | 0 (non-incremental) | — |

→ Zero forgetting **by construction** (physically isolated per-domain state), bit-exact
rollback, and own-domain accuracy slightly above the joint-training upper bound.

> ⚠️ **Scope of claim.** Zero forgetting here comes from *physical isolation*, the same
> mechanism as PackNet / HAT / PNN.

#### Language model

| model | params | tokens | val_loss | ppl |
|---|---|---|---|---|
| char-level (baseline) | 4.5 M | 111 M | 5.06 | 157.5 |
| char-level | 11.3 M | 111 M | 4.48 | 88.1 |
| **`base` (d=512, 8 layers, 32k BPE)** | **41.6 M** | **817 M** | **3.011** | **20.3** |

Cross-model comparison on identical Chinese text, using **bits-per-character** (the only
fair metric across different tokenizers):

| model | params | vocab | **bpc ↓** |
|---|---|---|---|
| this repo (41.6 M) | 41.6 M | 32k | **4.720** |
| Qwen2.5-0.5B | 494 M | 152k | **3.418** |

→ 38 % worse on bpc with **12× fewer parameters** and ~20,000× less training data.

#### Code-generated weights in the LM — 1.03× of global at 3e-4, unstable at 1e-3

`ffn_mode=code` could not train on the LM at all until two bugs were fixed:

- the FFN code path broadcast a per-sequence id where a decoder-only LM needs
  **per-position** ids — on a `(B, L)` tensor `word_ids.unsqueeze(1).expand(B, L)` raises, and
  on a `(B,)` tensor it gives every position the same token's weights;
- `CodeWeightLinear.forward` called `effective_weights()` first, materializing
  `(32k, 512, 512)` = **8.4 GB** on an 8 GB card. Replaced by two GEMMs using
  `W_t x = Σ_j s_j · U_j (V_jᵀ x)`; nothing larger than `(N, k, r)` is materialized.

Identical configs (`base`, ctx 256, batch 8, seed 2024, 2000 steps) — only `--ffn-mode`
differs:

| lr | `global` val_loss | `code` val_loss | ratio |
|---|---|---|---|
| 1e-3 | 7.195 | **50.696** | 7.05× — diverged after step ~500 |
| 3e-4 | 7.3391 | **7.5501** | **1.03×** — stable |

At 1e-3 the gradient norm jumps 7.3 (step 300) → 16,160 (step 500) while every parameter
norm stays flat (U/V grow 1.01–1.06× per 200 steps) — so this is not a weight explosion.
The spike window is where `ste_sign` begins flipping `param_shadow` signs: each flip is a
discrete jump in `W_t`, and STE differentiates through it as if it were smooth. Lowering the
learning rate lowers the flip frequency, and at 3e-4 the two curves track within 3% over the
full 2000 steps.

##### At 5000 steps the gap widens slowly instead of closing

| step | `global` | `code` | ratio |
|---|---|---|---|
| 500 | 7.8848 | 8.0353 | 1.02× |
| 2000 | 7.2476 | 7.5113 | 1.04× |
| 5000 | 6.8637 | 7.2969 | **1.06×** |

1.06× in loss is **1.54× in perplexity**, and the ratio is still creeping upward over the
last 3000 steps. That is not parity at longer training — it is a bounded-but-real deficit
that has not converged. Against the project's own acceptance criterion ("not worse, and
cheaper"), the *not worse* half is **not met** at 41.6 M scale.

##### The learning-rate window is much narrower, and that constrains the comparison

| lr | `code` val_loss @ 5000 |
|---|---|
| 1e-3 | diverged (50.7 by step 2000) |
| 6e-4 | diverged (16.1, mid-run excursion to 44.8) |
| 3e-4 | **7.2969** — best stable |
| 2e-4 | 7.3217 — stable, slightly worse |

`global` trains fine at 1e-3, so the baseline can use a learning rate the code path cannot.
3e-4 is the code path's practical optimum and is what every comparison above uses — the
deficit is therefore not an artifact of an unlucky shared hyper-parameter.

##### Capacity is not the fix — the binary activation is

More basis capacity barely moves the gap, and past a point it destabilises:

| variant | params vs `global` | val_loss @ 5000 | vs `global` |
|---|---|---|---|
| code k8 r32 (default) | −2.6% | 7.2969 | 1.063× |
| k10 r32 | +0.6% | 7.2674 | 1.059× |
| k8 r64 | +10% | 7.3715 | 1.074× |
| k16 r32 | +10% | 7.2106 | 1.051× |
| k16 r64 | +35% | 29.30 | diverged |

More `k` helps slightly (1.063 × → 1.051 ×), more `rank` hurts, and +35% capacity diverges
at the same learning rate. The deficit is not an under-parameterised basis.

The decisive arm changes only the activation, not the weight generation:

| arm | activations | weights | val_loss @ 5000 | vs `global` |
|---|---|---|---|---|
| `global` | continuous | dense, stored | 6.8637 | — |
| `code` (paper setting) | **sign** | generated from codes | 7.2969 | 1.063× |
| `code --act-mode identity` | continuous | generated from codes | 6.8960 | **1.005×** |

Removing the sign activation closes **93%** of the gap, on two seeds:

| | seed 2024 | seed 2025 |
|---|---|---|
| `global` | 6.8637 | 6.8629 |
| `code` + identity | 6.8960 | 6.9004 |
| ratio | 1.0050× | 1.0055× |

Seed spread is 0.0008 for `global` and 0.0044 for `code`, so 0.5% is above the noise but
small: **generating a token's weight matrix from its code costs 0.5% in loss (3.3% in
perplexity) versus storing it**, and the 6% deficit belongs to the binary activation.

This is consistent with BitNet b1.58, which quantises *weights* but keeps activations in
higher precision. This project bundled two constraints — code-generated weights and ±1
activations — and measured separately, only one of them is expensive.

⚠️ The caveat that travels with the number: these arms train ~10 M tokens (5000 steps ×
batch 8 × ctx 256), not the 817 M of the published baseline. "Parity" here is parity at a
short budget on a 41.6 M model; whether it survives the full budget is unmeasured.

##### Quantising the weights instead (BitNet b1.58 style)

If the sign activation is the expensive constraint, the opposite trade is to quantise the
*weights* and keep activations continuous. Weights are rounded to {−1, 0, +1} with per-tensor
absmean scaling and STE (the b1.58 recipe). On the code path this quantises the shared basis
factors `U`/`V` — the operands of the two GEMMs — so both GEMMs become "ternary weight ×
continuous activation".

| arm | weights | activations | val_loss @ 5000 | vs `global` |
|---|---|---|---|---|
| `global` | fp32 | continuous | 6.8637 | — |
| `global` + ternary | ternary | continuous | 6.8680 | **1.001×** |
| `code` + fp32, identity | fp32 | continuous | 6.8960 | 1.005× |
| `code` + ternary, identity | ternary | continuous | 6.9493 | 1.012× |
| `code` + fp32, sign | fp32 | sign | 7.2969 | 1.063× |

Ternary weights are nearly free on the dense model (+0.06% loss), but cost the code path
about **0.8% more** (6.8960 → 6.9493): the basis factors are shared by all 32,000 tokens, so
quantising them coarsely is harsher than quantising a dense per-token weight matrix. Even
so, ternary weights + continuous activations (1.012× loss, 8.9% ppl, 2.6% fewer parameters)
is far closer to `global` than the binary activation (1.063×, 54% ppl).

⚠️ Two caveats. Same short budget (~10 M tokens) and a single seed for the ternary arms.
And this quantises the *factors* `U`/`V`; the faithful b1.58 analogue would quantise the
per-token `W_t`, which needs materialising it in chunks and is a bigger change.

##### What this changes

The "not worse" criterion **can** be met — but not while the activation stays binary. The
cheapest route to parity is continuous activations; quantising the shared basis factors is
an option (1.2% loss), the sign activation is not (6.3%). Next: the full token budget, and
per-token `W_t` quantisation rather than factor quantisation.

#### Per-domain adaptation: code table vs LoRA — first measurement of criterion ②

One trained code+identity backbone (41.6 M, 10,000 steps on `corpus_mixed`, val 6.33) is
adapted to the belle instruction domain (`data/domain_instruct`, 62 M tokens) for 1500
steps, batch 8, same data and same budget for both arms. Old-domain val measures
retention; new-domain val measures adaptation.

| arm | trainable | deploy size | old-domain A | new-domain B |
|---|---|---|---|---|
| backbone (no adaptation) | — | — | 6.3317 | 6.2611 |
| code table, lr 3e-4 | 2.05 M (float shadow) | **250 KB** | 6.3508 (+0.019) | 6.1599 (−0.101) |
| LoRA r=16, lr 3e-4 | 0.85 M | 1.66 MB (fp16) | 6.3725 (+0.041) | 6.1114 (−0.150) |
| code table, lr 1e-4 | 2.05 M | 250 KB | 6.3393 (+0.008) | 6.1753 (−0.086) |
| LoRA r=16, lr 1e-4 | 0.85 M | 1.66 MB | 6.3559 (+0.024) | 6.1313 (−0.130) |

At matched lr and budget the code table gets about **two thirds** of LoRA's adaptation gain
(−0.101 vs −0.150 nats on the new domain), while costing **6.6× less storage** and drifting
less on the old domain (+0.019 vs +0.041).

Storage-matched control — shrinking LoRA keeps its edge:

| arm | storage | new-domain B | ΔB | ΔA |
|---|---|---|---|---|
| code table (lr 3e-4) | **250 KB** | 6.1599 | −0.101 | +0.019 |
| LoRA r=4 | 416 KB | 6.1301 | −0.131 | +0.029 |
| LoRA r=2 | **208 KB** | 6.1364 | −0.125 | +0.024 |

So of the two halves of criterion ②, "cheaper" holds and "matched quality" does not at this
budget: at equal storage LoRA r=2 (208 KB) still adapts more than the code table (250 KB),
−0.125 vs −0.101, with slightly more old-domain drift. The code table has 20× more trainable
shadow parameters than LoRA r=2 and still adapts less. Whether more steps close it is
unmeasured.

⚠️ Caveats: single seed, one backbone, one "domain" (belle instructions), 1500 adaptation
steps. The code table's 250 KB is the deploy-time artifact; training uses an 8 MB float
shadow, so the storage advantage is at deployment, not at training time.

##### Two implementation bugs this experiment exposed

- `sign_patterns()` used `if not param_shadow.requires_grad: return mask` as the
  `code_no_param` ablation switch. Freezing the base (as the LoRA arm must) therefore
  silently turned the code model into the ablation — every LoRA run scored 11.4 loss at
  step 1 instead of 5.8. Replaced by an explicit `use_param` flag; `03_bnn_ablation.py` sets
  it for the real ablation. Regression test in `selftest_code_fastpath.py`.
- LoRA injection renames `X.weight` to `X.base.weight`, so `--init-from` against a
  backbone checkpoint failed (missing 120 / unexpected 40). The loader now remaps those
  keys; `--lora-rank` remains the only path affected.

**Script / evidence.** `scripts/43_adapt_compare.py`, `scripts/08_train_lm.py
--init-from --freeze-base --adapt-code-table `--init-from --freeze-base --adapt-code-table | --lora-rank 16` ｜ `results/adapt/`

> With `k_basis=64` the code/LoRA ratios rise to 98% / 114–116% — see the k-sweep section below.

#### Single-token editing — criterion ③, first end-to-end test

`scripts/44_token_edit_demo.py` loads the code+identity backbone, freezes everything and
edits one token (`北京`, id 2419): only its shadow row is allowed to move.

| property | measured |
|---|---|
| only the edited token's weights change | exactly 1 row of `sign_patterns()` differs (2419); the other 31,999 are bit-identical |
| sequences without the token | logits **bit-identical** (max diff 0.000000) |
| windows containing the token (10 occurrences) | 718 / 2048 positions change — attention carries the edited hidden state downstream, as expected |
| single-bit granularity | flipping each of the 8 effective bits moves held-out target loss by +0.007 … +0.653 nats; flipping all 8: +1.020 |
| gradient edit (fit 64 windows) | in-sample target loss 6.106 → 6.052, held-out 6.165 → 6.172 — does not generalise |
| rollback | restoring the shadow gives bit-identical logits (max diff 0.000000) |

So at the mechanism level ③ works: the edit is exactly localised, exactly reversible, and
changes behaviour at the edited token. What does not work yet is *leverage*: none of the 8
single-bit flips improves held-out loss, so the learned pattern is a local optimum at this
granularity.

⚠️ The reason is a configuration fact found while running this test: `sign_patterns()` uses
only the first `k_basis` columns of `param_shadow`. This LM runs with `k_basis=8,
param_bits=64`, so **each token has 8 effective code bits, not 64** — the other 56 columns
are dead: changing them cannot affect the forward pass, yet they are counted in the reported
per-token parameter total (2,048,000 floats, of which 1,792,000 are dead). Raising `k`
(`k=16` already recovers part of the capacity gap) is the obvious way to give edits more
leverage.

**Script / evidence.** `scripts/44_token_edit_demo.py` ｜ `results/token_edit/`

> With `k_basis=64`, 20 of 64 single-bit flips improve held-out (best −0.051) — see the k-sweep section below.

> Note: the `41.6 M` model in the table above is a **standard Transformer** (`ffn_mode=global`)
> — the 3.011 val_loss predates this parity result.

**Script / evidence.** `scripts/08_train_lm.py --ffn-mode {global,code} --lr {1e-3,3e-4}` ｜ `results/code_parity_lm.json`, `results/code_parity/`


#### Raising `k_basis`: 8 → 16 → 64 — the effective code bits were the bottleneck

The ③ test above found that `sign_patterns()` reads only the first `k_basis` columns of
`param_shadow`; the LM's default `k_basis=8, param_bits=64` gave each token **8 effective
code bits** with 56 dead columns. Raising `k` (and lowering `rank` so that `k · rank`, hence
the basis parameter count, is unchanged) moves every measurement in the same direction.

**Backbone quality** (10,000 steps, lr 3e-4, batch 8, ctx 256, seed 2024, `corpus_mixed`):

| backbone | k / rank | params | effective bits | val_loss A | vs `global` |
|---|---|---|---|---|---|
| `global` (dense, continuous act) | — | 41.56 M | — | 6.2010 | — |
| `code k8 r32` | 8 / 32 | 40.48 M | 8 | 6.3317 | 2.1% worse (−2.6% params) |
| `code k16 r32` | 16 / 32 | 45.72 M | 16 | 6.2394 | 0.6% worse (+10% params) |
| `code k64 r8` | 64 / 8 | 45.72 M | **64** | **6.1149** | **1.4% better (+10% params)** |
| `code k64 r5` | 64 / 5 | 41.79 M | **64** | 6.2226 | 0.35% worse (+0.55% params) |

k16 r32 and k64 r8 have the **same** parameter count (k·r = 512 per layer): 64 basis matrices
of rank 8 beat 16 of rank 32 by 0.12 nats — it is the number of masks/bits that pays, not
the rank. k64 r5 (41.79 M) is the **equal-parameter** point against `global` (41.56 M,
+0.55% params): 6.2226 — **0.35% behind dense** (+1.05% ppl) at 10k steps, i.e. parity within
a third of a percent rather than a win. Adding 10% parameters (k64 r8) turns that into 1.4%
ahead. (The "0.5% parity" in the section above was a 5000-step budget at k=8; at 10k steps
k=8 is 2.1% behind dense at −2.6% params.)

**Criterion ② — per-domain adaptation** (1500 steps to belle instructions, lr 3e-4, from
each backbone; ΔA = old-domain drift, ΔB = new-domain gain):

| backbone | code table ΔA / ΔB | LoRA r=16 ΔA / ΔB | LoRA r=2 ΔA / ΔB | code / r16 | code / r2 |
|---|---|---|---|---|---|
| k8 r32 | +0.019 / −0.101 | +0.041 / −0.150 | +0.024 / −0.125 | 68% | 81% |
| k16 r32 | +0.020 / −0.109 | +0.039 / −0.138 | +0.025 / −0.116 | 79% | 94% |
| k64 r8 | +0.026 / **−0.148** | +0.039 / −0.151 | +0.022 / −0.130 | **98%** | **114%** |
| k64 r5 | +0.025 / **−0.144** | +0.038 / −0.147 | +0.023 / −0.124 | **98%** | **116%** |

At k=64 the code table (250 KB) reaches **98% of LoRA r=16's adaptation gain (1.66 MB)** and
**114–116% of the storage-matched LoRA r=2 (208 KB)**, with slightly more old-domain drift
than r=2 (+0.025–0.026 vs +0.022–0.023). Criterion ② ("lower cost at matched quality") is
met at k=64 both at **equal parameters** (k64 r5) and at +10% parameters (k64 r8).

**Criterion ③ — single-token editing** (same harness; 64 train / 32 held-out windows):

| backbone | effective bits | single-bit flips that improve held-out | best flip | gradient edit: train → held-out |
|---|---|---|---|---|
| k8 r32 | 8 | 0 / 8 | +0.007 (all worse) | 6.106 → 6.052 / 6.165 → 6.172 |
| k16 r32 | 16 | 3 / 16 | −0.023 | 5.941 → 5.906 / 5.886 → 6.134 |
| k64 r8 | 64 | **20 / 64** | **−0.051** | 5.851 → 5.618 / 5.779 → 6.281 |
| k64 r5 | 64 | 19 / 64 | −0.022 | 5.879 → 5.719 / 5.941 → 6.312 |

Editing leverage scales with the bit count (0 → 3 → 20 improving single-bit flips) while the
mechanism properties stay exact at every k (one row changes, absent-token logits and
rollback bit-identical). The gradient edit still overfits at every k — with 64 bits it
overfits harder (held-out +0.50 nats at k64 r8, +0.37 at k64 r5). A larger edit set (512
train windows / 768 target positions, 128 held-out / 194 positions, lr 0.002, 300 steps)
reduces the damage to +0.07 nats but still does not improve held-out (train 6.099 → 6.082,
held-out 5.810 → 5.880; `results/token_edit/edit_v2_big.json`). So gradient editing this
token's 64-bit row does not generalise: the learned row is already near a local optimum for
its contexts, and the exhaustive single-bit search finds only small improvements. That is a
property of the edit procedure, not of the code format.

**Script / evidence.** `scripts/08_train_lm.py --k-basis {8,16,64} --rank {32,32,8,5}` ｜
`results/code_parity/global_10k/`, `results/adapt_k16/`, `results/adapt_k64r8/`,
`results/adapt_k64r5/`, `results/adapt/matched_storage.json`, `results/k_sweep_summary.json`,
`results/token_edit/edit_v2_big.json`

**Loader fixes found while sampling the k=64 model.** (1) `scripts/12_generate.py` and
`scripts/31_serve_chat.py` built the model with the default `k_basis=8, rank=32`, so loading a
`k=16/64` checkpoint raised shape mismatches; both now pass `k_basis` / `rank` from the
checkpoint's `args` (older k=8 checkpoints still load). (2) They also never restored `act_mode`
(module default `sign`), so the `identity`-trained k64 model was first sampled in the wrong
mode and came out as word salad; both now set `ACT_MODE` from `args`. With the fix the k64 r8
10k-step backbone is locally fluent but rambling (see the hot-update section below); the
817M-token dense baseline answers "问：你好，你是谁？\n答：" with a fluent but invented
"您好，我是李华…" — still a base model, not an instruction model.


#### Parameter hot update (runtime for criterion ③): 2.27 ms table switch, 0.47 ms bit flip, bit-exact rollback

`cabinet_bnn/bnn/hotswap.py` (`CodeTableStore`) makes the per-token table a **hot-swappable
parameter**. The only per-token parameter of this model is `param_shadow`
(32,000 × 64 fp32 = 8,192,000 bytes). A snapshot is a CPU copy of that tensor;
`activate(name)` is one `copy_` into the live table followed by `refresh_codes()` — no
restart, no weight reload, no backbone retrain. `reset()` returns to `base`.
`flip_bits(token, bits)` negates selected entries of one row; `set_row` replaces a whole
row; `export` / `import_` / `load_checkpoint` move snapshots to disk or pull `param_shadow`
straight out of a training checkpoint. All writes take a lock; `31_serve_chat.py` passes
its generation lock (an `RLock`), so a hot update waits for an in-flight generation to
finish and then applies in milliseconds.

**End-to-end demo on real weights** (`scripts/33_hot_update_demo.py`; k64 r8 backbone, 10k
steps; domain table = the ② `code_table` arm, 1500 steps on belle instructions):

| live table | val A (corpus_mixed) | val B (domain_instruct) |
|---|---|---|
| `base` (start) | 6.1149 | 6.0505 |
| `instruct` after `activate("instruct")` | 6.1406 | **5.9025** |
| `base` after `activate("base")` | 6.1149 | 6.0505 |

The second row reproduces ②'s recorded numbers exactly (6.1406 / 5.9025), with no weight
reload in between; after rollback a fixed batch's logits are **bit-identical** to the
start (max|Δ| = 0). Latency (CUDA synchronised, median): `activate` **2.27 ms**,
`flip_bits` **0.47 ms**.

**Single-token hot edit**: `flip_bits(token 2419 = 北京, bit 9)` changes exactly one number
of `param_shadow` (row 2419, column 9); held-out target cross-entropy on 32 windows /
53 positions goes 5.7791 → 5.7278 (**−0.0512**, the best single-bit flip from ③); logits
on 8 windows without the token: max|Δ| = 0; on 8 windows with the token: 718 / 2048
positions change. `activate("base")` brings the target CE back to 5.7791 and the logits
back bit-exactly.

**HTTP API** (`scripts/31_serve_chat.py`; tested against a running server — 16 checks):

```
GET  /api/code_tables                        → state: tables, active, dirty, version
POST /api/code_tables/activate  {"name": …}  → hot switch (waits for in-flight generation)
POST /api/code_tables/reset
POST /api/code_tables/flip      {"token": "北京"|2419, "bits": [9]}
POST /api/code_tables/snapshot  {"name": …, "note": …}
POST /api/code_tables/load      {"name": …, "path": …}
```

Start with a preloaded table: `python scripts/31_serve_chat.py --ckpt <k64 ckpt>
--data-dir data/corpus_mixed --hot-table instruct=results/adapt_k64r8/arm_code_table/final.pt`.
The web page shows a "参数热更新" bar with a table selector, a hot-switch button and a
rollback button.

**What is *not* hot-swappable (honest scope).** Only `param_shadow` is. The dense weights
(embedding, attention, w2) still need a checkpoint reload; what changes instantly is the
per-token table. Snapshots are fp32 (8.19 MB each), not the 250 KB sign-bit export. And
these k=64 ckpts were trained with `--act-mode identity`: the 64 per-token entries are
continuous values (a "soft bit"), so "flip a bit" means negating one entry (the sign of
its contribution); in the older `sign`-mode models the same call flips a ±1 code bit.

**Two loader bugs fixed on the way.** (1) `12_generate.py` / `31_serve_chat.py` restored
`k_basis` / `rank` but not `act_mode` (module default `sign`), so the `identity`-trained
k64 models were first sampled with the wrong activation — and came out as word salad. Both
now set `ACT_MODE` from `ckpt["args"]["act_mode"]`. With that fix the k64 r8 10k-step
backbone is **locally fluent but rambling** Chinese: `人工智能是` → `人工智能产业的重要领域，
是人工智能产业。人工智能可以通过自动化、人工智能、机器人、工业互联网…`; it still does not
follow the prompt. The k-sweep note above quoted the pre-fix sample; that quote is void.

**Scripts / evidence.** `scripts/selftest_hotswap.py` (31 assertions, CPU),
`scripts/33_hot_update_demo.py` → `results/hot_update_demo.json`,
`cabinet_bnn/bnn/hotswap.py`, `scripts/31_serve_chat.py`, `web/chat.html`.


#### MoE-style sparse FFN — implemented and tested, but the fair comparison is not yet done

Instead of summing over all `k` basis matrices, each token activates only `k'`:

```
dense:  W_t = Σ_{j=1..k}     s_j(t)·B_j
MoE:    W_t = Σ_{j ∈ TopK'}  s_j(t)·B_j
```

Routing is derived from the hash bits (`expert_j = (h >> off_j) % k`), so there is
**no router network and no load-balancing loss** — balance is structural.

Measured (base preset, `k=16`, `k'=4`, `d_ff=256`, `rank=16`):

| property | value |
|---|---|
| parameters per layer | **327,680** = 15.6 % of a standard FFN (2,097,152) |
| load balance | normalised entropy **1.0000**, all 16 experts used, max share 0.064 |
| sparse **write** | editing one token changes only its own `k'=4` experts; **0** other tokens affected |
| KV-cache equivalence | 1.2e-06 against the growing-prefix path |

The sparse-write property is the one that matters for the project's goal: the
blast radius of editing a token's code is `k'/k` rather than 1.

> ⚠️ **The fine-tuning comparison was not a fair test and is not reported as a
> result.** The MoE run replaced a *trained* FFN with a *random* one, so at
> step 1000 it was still relearning an FFN (val_loss 4.5492 against the control's
> ~2.97) and could not isolate the MoE mechanism. A fair comparison must train
> both sides from scratch, or reset the FFN on both sides. The run was stopped
> rather than reported.


---

[← Back to README](../README.md) ｜ [中文](../README.zh.md)
