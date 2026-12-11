# MixLoop
*Depth — serving looped language models at heterogeneous per-request depth, via per-depth LoRA adapters.*

**TL;DR:** Looped language models re-run a block of layers N times with shared weights; the sweet-spot N depends on the query's compute budget. MixLoop trains a **separate LoRA adapter per recurrence depth** on a shared backbone, pairs it with loop-level scheduling and depth-aware memory management, and serves requests at mixed depths. Reports up to 2.36× throughput over prior serving stacks for looped LMs.

**Prereqs:** [lora](../post-training/fine-tuning/lora.md), [looped-lms](../architectures/looped-lms.md)
**Related:** [refmem](./refmem.md), [multi-lora-training](../systems/multi-lora-training.md)

---

## What it is

A serving system for **looped language models** (a class where a block is applied repeatedly with the same weights — see `../architectures/looped-lms.md`). The problem: a cheap chat query wants 1 loop pass; a hard reasoning query wants 8. Prior serving stacks either fix the loop count globally (wasting compute) or recompile per-depth (unusable under heterogeneous traffic).

## How it works

- **Per-depth low-rank adapters.** For each supported recurrence depth `d`, train a small LoRA adapter on the shared backbone. The adapter specializes the behaviour of the block when it's being applied for the `d`-th time.
- **Loop-level scheduling.** Requests tagged with their target depth are packed so that iterations of the same depth share kernels; the scheduler balances per-depth throughput against latency SLOs.
- **Depth-aware memory management.** KV cache sizing and eviction are tied to the request's depth; a depth-1 query doesn't pre-reserve memory for depth-8 traffic.
- **Theory.** The paper gives conditions under which the per-depth adapter strictly reduces cross-entropy over sharing a single adapter — roughly, when the block's effective function at different depths is distinguishable above a measurable threshold.

## Why it matters

- Looped LMs (see paper #14 / MiMiMo) are a plausible path to more reasoning depth without parameter cost. Serving them well is the missing piece.
- Reports **2.36× throughput** at lower p99 latency under heterogeneous depth mixes.
- MixLoop is to looped LMs what vLLM was to standard transformers: the serving layer that turned a research idea into something that can carry production traffic.

## Gotchas & tricks

- Training N adapters costs N × adapter-training time, though shared base makes this cheap; see multi-lora-training.md for the batched case.
- At small loop depths (1–2), per-depth specialization gives thin gains; the win concentrates at depth ≥ 4.
- Depth-mixed batching across requests only works if the loop block is kernel-stable at different depths; pathological blocks may re-serialize.

## Sources

- Paper: *MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design* — He et al. (Amazon AGI), 2026 — [arXiv:2612.15467](https://arxiv.org/abs/2612.15467)
