# LoopServe
*Depth — serving system for looped language models with a step-level scheduler below the token-level scheduler.*

**TL;DR:** Looped language models (LoopLMs) run variable-depth internal loops per token. Standard LLM servers (vLLM, SGLang) only schedule *between* tokens, so GPU idles mid-loop on steps with low batch coherence. LoopServe adds a **step-level scheduler** below the token-level one: a declarative loop spec and a single shared step state let the serving layer batch across loops at step granularity. Reports higher GPU utilization and throughput than fixed-depth vLLM, loop-sglang, and a patched vLLM across four LoopLM families, with ~0.9% control overhead.

**Prereqs:** [README.md](README.md)
**Related:** [../systems/ray.md](../systems/ray.md)

---

## What it is

A serving runtime for LoopLMs — architectures where each decoded token may execute 1 to N internal reasoning or compute loops before being emitted (Universal Transformer family, adaptive-compute transformers, Mixture-of-Depths variants). Token-level serving treats each loop step as an opaque chunk of a single request; LoopServe treats it as a schedulable unit across requests in the batch.

## How it works

Two abstractions do the work:

- **Declarative loop spec.** Each LoopLM family exposes a short declarative description of its loop structure: how many iterations, what per-step state is carried, whether iterations across requests can be fused. The serving layer plans against this spec instead of coupling to model-specific code.
- **Shared step state.** Within a batch, all requests currently at step `k` share a single batched state tensor. New requests join the batch at step 0; requests whose loops terminate early drop out. The scheduler re-balances the batch at step boundaries to keep tensor cores busy.

The scheduler sits *below* the usual continuous-batching token scheduler. Token scheduling admits new sequences; step scheduling optimizes within a sequence's intra-token loop structure. This two-level hierarchy keeps the familiar continuous-batching interface at the top while recovering GPU utilization at the bottom.

Reported overhead: **~0.9%** control-plane cost — small enough that the step-level scheduler is pure win when loops are present, and can be transparently disabled for ordinary (fixed-depth) models.

## Why it matters

LoopLMs are returning: Universal Transformers, Adaptive Compute Transformers, Mixture-of-Depths, and various "think longer" training schemes all introduce per-token compute variability that the standard serving stack mis-handles. LoopServe is an early public answer to how to serve them efficiently. The architectural idea — step-level scheduling beneath token-level scheduling — generalizes to any model with intra-token variable compute (speculative decoding with variable draft lengths, adaptive early-exit, test-time search with per-token depth).

## Gotchas & tricks

- **Batch fragmentation.** If requests in a batch have wildly different loop depths, the shared step state under-fills. Scheduler packs requests with similar expected depths together.
- **Early-exit handling.** Mid-batch loop termination either introduces padding (wastes compute) or triggers re-batching (adds control overhead). The paper tunes a threshold for when to re-batch vs. pad.
- **Memory shape changes mid-batch.** Shared step state means the HBM layout shifts as requests join/leave. Pre-reserving max-batch tensors helps; fragmentation is a real concern on long-running servers.
- **Not a replacement for continuous batching.** LoopServe layers under continuous batching; removing the token-level scheduler regresses throughput on short-loop workloads.

## Sources

- Paper: *LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity* — Cho, Kim, Moon, Choi, Kwon (KAIST), 2026 — [arXiv:2612.20507](https://arxiv.org/abs/2612.20507)
