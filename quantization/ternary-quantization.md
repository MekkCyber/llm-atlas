# Ternary quantization

*Depth — language models with weights in {−1, 0, +1} and learned shared scaling, trained via distillation and served on CPUs.*

**TL;DR:** Train (not post-hoc quantize) a model whose weights are ternary — each weight is one of {−1, 0, +1} — with **shared per-group scales**. Distill from an uncompressed teacher (Qwen3.5-9B in the Ternix paper) with online supervision; pair with table-lookup compute kernels and parallel scheduling for CPU deployment. **Ternix-9B** fits in a **2.53 GB** file, retains **~77% of BF16 teacher quality**, and runs at **32 tok/s on an Intel Core Ultra 5** and **52 tok/s on an Apple M6** — no GPU.

**Prereqs:** [_number-formats](_number-formats.md), [fp8](fp8.md)
**Related:** [../post-training/fine-tuning/on-policy-distillation](../post-training/fine-tuning/on-policy-distillation.md)

---

## What it is

A **training-time** compression regime: weights are quantized to {−1, 0, +1} *during* training, not post-hoc. Each group of weights shares a scalar scale $s_g$ so the effective weight is $s_g \cdot w$ with $w \in \{-1, 0, +1\}$.

Positioned against two neighbors:

- **Post-training 1-bit / INT4 methods** (GPTQ, AWQ, SmoothQuant): compress a trained model; quality degrades monotonically with bit-width.
- **BitNet 1.58-bit lineage**: also ternary and trained from scratch; Ternix's distinction is distilling from an existing larger teacher rather than training from scratch.

Ternix is the latter path: take a strong existing teacher (Qwen3.5-9B), distill into a ternary student with online supervision, and ship a CPU-ready artifact.

## How it works

### Weight representation

```
w_eff[i] = s_g[i] * t[i]          t[i] ∈ {-1, 0, +1}, s_g ∈ ℝ per group g
```

- Each group of weights (usually a row or a tile of a matrix) shares a scale.
- The ternary digit $t[i]$ fits in ~1.58 bits in theory; packed storage uses 2 bits/weight in practice (or denser with bit-packing).

### Training: online distillation from a teacher

```
for step in range(n_steps):
    batch = sample_data()
    y_t = teacher(batch).logits         # BF16 teacher, frozen
    y_s = student_ternary(batch).logits # ternary weights, shared scales
    loss = KL(y_t || y_s)                # (or combined with CE)
    student.update(loss)                 # updates continuous latent weights
    ternary_weights = sign_quantize(latent_weights, group_scales)
```

The student maintains **continuous latent weights** that update normally; a **straight-through estimator (STE)** or similar quantization passes the ternary rounding during the forward and lets gradients flow in the backward. Shared scales $s_g$ are also learned.

Online distillation (teacher samples / scores along training) is the key: it keeps the student's ternary distribution close to the teacher without a separately generated SFT corpus.

### CPU deployment

- **Compact weight encoding.** Pack ternary digits + per-group scales for cache-friendly reads.
- **Table-lookup compute.** Replace ternary multiplies with signed adds and precomputed sum-tables; matmul reduces to selecting and summing rows.
- **Parallel scheduling.** Thread-level and SIMD parallelism tuned to CPU memory hierarchy.

## Why it matters

- **Shipping-grade CPU inference for 9B models.** 32 tok/s on an Intel Core Ultra 5 and 52 tok/s on an Apple M6 is responsive enough for interactive use, with no GPU required.
- **2.53 GB on disk.** Fits in RAM on any modern laptop.
- **77% of teacher quality on the paper's mean.** The quality delta is real but small relative to the deployment envelope it opens.
- **Reusable recipe.** Anyone with a strong teacher can ternary-distill a student for CPU targets. Changes the "LLM on a laptop" story from quantized inference of a 3B model to a real 9B.

## Gotchas & tricks

- **Not the same as post-training 1.58-bit.** BitNet-lineage papers also train from scratch; Ternix distills — fewer tokens-to-train, strong-teacher-dependent.
- **Group-wise scales matter.** Too few groups loses accuracy; too many erodes the memory win. The paper's grouping is tuned per layer type.
- **STE choice is non-trivial.** The gradient estimator for the sign/round pass affects both convergence and final quality. Variants: scaled-STE, PACT-style clipping, trained scale factors.
- **CPU kernels are the real engineering.** Without table-lookup matmul and SIMD-aware scheduling, the memory win doesn't translate into throughput. The 32/52 tok/s numbers are deployment numbers, not model-only numbers.
- **The teacher dominates the ceiling.** A ternary student can only approach — not exceed — its teacher. Choose the biggest, highest-quality teacher you can afford to distill from.
- **Long-context cost is HBM-bandwidth-dominated for FP16/FP8 models.** Ternary on CPU shifts the bottleneck to L3 cache bandwidth and memory-channel count — profile accordingly.

## Sources

- Paper: *Ternix: Learning and Deploying Ternary Language Models with Shared Scaling* — Xu, Ji, Sun, Zhuo, 2026 — arXiv:2611.36480. Introduces Ternix-9B, the online-distillation recipe from Qwen3.5-9B, group-wise shared scales, CPU kernels, and the deployment numbers.
- Related: *BitNet b1.58* — Ma et al., 2024 — the ternary-from-scratch reference point.
