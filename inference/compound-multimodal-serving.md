# Compound Multimodal Serving (Omni-Flow)
*Depth — three-plane serving architecture (Control / Data / Compute) for any-to-any multimodal models.*

**TL;DR:** Multimodal models that mix encoders, a language backbone, diffusion modules, and codecs don't fit single-model serving stacks: inter-stage cycles, shared state (KV, weights), and heterogeneous compute kernels push the complexity into the serving framework. Omni-Flow decomposes serving into three planes — Control Flow (orchestration), Data Flow (shared state), Compute Flow (model execution) — so model code stays separate from infrastructure. 20 public models onboarded without framework-core changes; throughput and latency gains over vLLM-Omni and SGLang-Omni on BAGEL and Qwen3-Omni.

**Prereqs:** [README.md](README.md), [../multimodal/README.md](../multimodal/README.md)
**Related:** [prefix-aware-colocation.md](prefix-aware-colocation.md)

---

## What it is

A serving framework for "compound" multimodal models: pipelines whose stages have cycles (a text output feeds a diffusion stage that feeds a vision encoder that feeds the language backbone again), share state across stages (the language backbone's KV is used downstream), and need different execution kernels per stage. Omni-Flow is organized around three orthogonal planes:

- **Control Flow.** Orchestrates stages, decides what runs when, handles branching and cycles. Model-agnostic.
- **Data Flow.** Owns shared state — KV caches, model weights, intermediate tensors. Provides a typed get/put interface so stages don't talk directly.
- **Compute Flow.** Runs model code. A stage registers a declaration of what it needs from Data Flow and what it emits to Control Flow; the executor handles the rest.

## How it works

A new model plugs in by declaring:

- Its stages (encoder, decoder, diffusion step, codec) and their data dependencies.
- What each stage reads (which KV cache / weight set / intermediate tensor) and writes.
- Whether a stage is streaming or batched, and whether it can be cross-process.

Given declarations, the Omni-Flow runtime builds a DAG-with-cycles and schedules stages. Shared state (KV, weights) lives in Data Flow and is referenced by handle; stages never pass raw tensors to each other. For performance:

- **Near-native throughput for cross-process stages.** Decoupling diffusion from the LM backbone across processes used to pay a serialization tax; Data Flow's handle-based sharing lets each stage run in its optimal process without copying intermediates.
- **No model-specific code in the framework core.** The paper reports 20 public multimodal models onboarded without forking.

The three planes are orthogonal: if a new model needs a new kernel, that goes in Compute Flow; if it needs a new scheduling policy, that goes in Control Flow; if it needs a new shared-state type, that goes in Data Flow.

## Why it matters

- **Multimodal serving was held back by stack-per-model.** Each major multimodal release (BAGEL, Qwen-Omni, etc.) has needed its own custom serving glue. Omni-Flow is an existence proof that the right abstraction lets one framework cover many.
- **Compound workloads are the trend.** Modern multimodal pipelines (voice in, image + text out, with tool calls in between) are DAGs with cycles — exactly the shape Omni-Flow is built for.
- **Decouples scheduling from execution.** Changes to the scheduler don't touch model code; changes to models don't touch the scheduler. This matters for teams iterating quickly on both.
- **Positioned opposite vLLM-Omni / SGLang-Omni.** Those extend a single-engine design toward multimodal; Omni-Flow's three-plane split is a cleaner abstraction for any-to-any.

## Gotchas & tricks

- **Declaration quality matters.** A stage that lies about what it reads (e.g. silently touches a cache it didn't declare) breaks scheduling invariants. The framework needs a validation step on registration.
- **Cross-process gains need careful handle design.** The point of Data Flow is to avoid tensor copies. If handles implicitly copy under certain backends (e.g. different GPUs), the near-native throughput claim weakens.
- **Diffusion steps are long tail.** A diffusion stage can dominate latency even if its share of compute looks small. Control Flow should account for stage latency spread, not just average throughput.
- **Not a replacement for per-stage kernel optimization.** Omni-Flow organizes work; the stage kernels still have to be fast individually (flash-attention for LM, optimized UNets for diffusion).
- **Pairs with [prefix-aware-colocation.md](prefix-aware-colocation.md).** Omni-Flow handles the intra-pipeline side; prefix-aware placement handles inter-replica scheduling. Different layers of the stack.

## Sources

- Paper: *Omni-Flow: A Decoupled Inference Framework for Compound Multimodal Models* — Xiao et al., 2026 — arXiv [2606.31093](https://arxiv.org/abs/2606.31093).
