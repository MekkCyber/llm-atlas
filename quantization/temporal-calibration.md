# Temporal Calibration for Quantized Video / World Models

*Depth — a PTQ calibration pass that distributes a low-rank correction budget across layers by their causal-attention sensitivity to downstream chunks, restoring long-rollout quality under aggressive quantization.*

**TL;DR:** Uniform post-training quantization (PTQ) on **causal video world models** silently corrupts long rollouts: quantization error propagates forward through the KV cache across chunks, compounding over time. TRACER scores each layer by how much its attention outputs influence *future* chunks and spends a **low-rank correction budget** on the high-sensitivity layers. On W4A8 across four world models and four quantizers, it reports up to −30.7% end-to-end latency and −59.0% peak memory vs. BF16 with visibly higher long-rollout quality than uniform PTQ.

**Prereqs:** [fp8](fp8.md), [_number-formats](_number-formats.md)
**Related:** [../pre-training/fp8-training](../pre-training/fp8-training.md), [README](README.md)

---

## What it is

Standard PTQ fits a per-tensor or per-channel scale factor via a short calibration pass on representative data. Temporal calibration specializes this to **temporal-autoregressive** generators (causal video world models, long-horizon diffusion with KV cache) where:

- Activations at chunk $t$ are produced from a KV cache that was itself produced from quantized activations at chunks $< t$.
- Quantization error compounds: small per-step bias becomes large drift after many chunks.
- Error is not uniform across layers — some attention layers dominate how information from early chunks reaches late chunks.

The remedy is a **low-rank correction** $\Delta W_\ell = U_\ell V_\ell^\top$ added back to the quantized weights of selected layer $\ell$, with $U_\ell, V_\ell$ fit to minimize downstream-chunk output drift. Rank budget is allocated across layers by a **causal-attention-sensitivity** score.

## How it works

1. **Quantize** all weights with your chosen scheme (e.g. W4A8).
2. **Score each attention layer's temporal sensitivity**: run paired fp16 and quantized rollouts on a calibration set; measure, for each layer, how much perturbing its attention output at chunk $t$ changes outputs at chunks $t+k$ for a range of $k$.
3. **Allocate low-rank budget** across layers proportional to temporal sensitivity. Layers whose errors wash out quickly get little budget; layers that propagate error across many chunks get most.
4. **Fit $\Delta W_\ell$** (via a small SVD-regularized least-squares) to minimize the average output deviation between fp16 and quantized rollouts across the horizon.
5. At inference, add $\Delta W_\ell$ into the quantized weights (or keep it as a separate low-rank residual multiplied in with minimal cost).

Rank per layer is typically small enough that the aggregate parameter overhead is a few percent; memory and latency savings from quantization are largely preserved.

## Why it matters

- **Aligns quantization with the actual failure mode.** Prior PTQ research measured per-chunk quality; TRACER's sensitivity-weighted correction targets drift *over* chunks, which is what users see as rollout degradation.
- **Pattern generalizes beyond video.** Any causal, KV-cached generator (video world models, long-horizon reasoning with sliding KV, streaming TTS) has the same forward-coupled error structure.
- **Practical deployment knob.** Correction budget is a single scalar that trades parameter overhead for rollout quality — a cleaner dial than "which layers to keep in fp16".
- **Stacks with FP8 training.** A model natively trained in FP8 can still benefit from a temporal-calibration pass when deployed at W4A8 for inference.

## Gotchas & tricks

- **Calibration data has to include long rollouts.** A short calibration set hides the compounding failure the method is designed to fix.
- **Rank-1 corrections underperform.** Compounded error isn't a single direction; small (4–16) ranks are the typical sweet spot.
- **Sensitivity scoring is the expensive step.** Can be amortized — compute once per model, reuse across quantizer configs.
- **Doesn't fix activation outliers.** Combine with activation-outlier mitigations (SmoothQuant-style) when the quantizer struggles at the per-channel level.
- **Not needed for non-causal diffusion.** Encoder–decoder / parallel-sampling diffusion doesn't have a KV-cache path and uniform PTQ suffices.

## Sources

- Paper: *TRACER: Temporal Response-Aware Calibration for Error Reduction in Quantized Causal World Models* — Yuan et al., 2026 — [arXiv:2612.35525](https://arxiv.org/abs/2612.35525).
- Background: AWQ, SmoothQuant — activation-aware PTQ ancestors.
