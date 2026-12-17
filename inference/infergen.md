# InferGen — Model-Agnostic Inference Compiler
*Depth — compile a PyTorch training-time forward pass into incremental (KV-cached, step-by-step) execution on vLLM, SGLang, or Transformers, without changing model code.*

**TL;DR:** The usual path from "new model" to "cheap serving" is weeks of engine-specific integration: writing a KV-cached forward, mapping ops to fused kernels, ensuring batched prefill/decode semantics match. InferGen reframes this as **program transformation**: take the model's own training forward, auto-derive the incremental form, and lower it to whichever inference engine the user has. Generates working inference in **<30 s** per model; up to **789× throughput** vs stock runtimes for models without native engine support; **1.00× geomean** vs native vLLM for models vLLM already supports.

**Prereqs:** [inference README](README.md)
**Related:** [systems README](../systems/README.md), [fundamentals/attention](../fundamentals/attention.md)

---

## What it is

A compiler + runtime pair. The compiler consumes a model's PyTorch forward and emits an *incremental* forward: a graph that, given cached per-step state, advances by one token (or a small chunk) rather than recomputing the whole sequence. The runtime lowers that graph to vLLM, SGLang, Hugging Face Transformers, or a built-in native backend.

The contribution is model-agnosticism: new architectures (custom attention, hybrid state-space blocks, bespoke MoE routing) get first-class serving the day they land, without engine maintainers writing a manual port.

## How it works

Three stages:

1. **Trace.** Capture the model's training forward as a static graph (standard torch.compile/dynamo-style trace).
2. **Split and cache.** Identify sub-computations whose outputs depend only on past tokens; mark them as *cacheable state* (this is the generalized KV cache — covers attention KV, SSM hidden states, router stats, anything stable across decode steps). Rewrite the graph so cached state is read/updated instead of recomputed.
3. **Lower.** Emit the incremental graph against each engine's API. For vLLM, map ops to its paged-attention / scheduler primitives; for SGLang, its radix-cache; for Transformers, straightforward loop. Fall back to a native runtime when no engine matches.

Compile budget stays under 30 seconds because the trace is model-sized, not calibration-sized.

## Why it matters

- **Shrinks "paper → serving" gap.** Research models (new attention, new MoE routing, hybrid blocks) are not stuck waiting for engine-specific ports.
- **Frees engine authors.** vLLM / SGLang don't need to add per-model patches to cover every new architecture — InferGen does the lowering.
- **Benchmarks match native.** 1.00× geomean against native vLLM says the compiler doesn't leave throughput on the table for the models engines already support — so there's no "research mode" vs "production mode" cliff.

## Gotchas & tricks

- **Cacheable-state identification is the hard part.** Non-standard attention variants need the compiler to recognize what to cache; failures here fall back to full recomputation and lose throughput.
- **Engine feature coverage varies.** Not every target engine has, e.g., chunked prefill or disaggregated decode; the compiler can only lower to what the engine exposes.
- **789× is for the pathological case.** It's "model without native engine support" vs its stock reference. The relevant number for most users is parity with native vLLM, which the paper reports.

## Sources

- Paper: *No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference* — Sun et al., 2026 — https://arxiv.org/abs/2612.18018
