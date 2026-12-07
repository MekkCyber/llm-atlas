# Kernel Formal Verification (TensorLean)
*Depth — formally verifying production GPU kernels by checking compiled PTX against reusable tensor-level specs.*

**TL;DR:** A silent correctness bug in a FlashAttention-class GPU kernel can quietly corrupt frontier training runs. TensorLean is the first framework to formally verify *production* GPU kernels: it checks a kernel's compiled PTX against tensor-level specifications that are shared across thousands of kernel instances. From PTX, it builds a symbolic happens-before graph over Lean-mechanised PTX semantics; proves data-race freedom and termination (reducing concurrency to sequential execution); proves functional correctness over reals with SMT; and finally lifts to floating-point PTX via inductive round-off bound inference. Covered 2,078 instances / 143 kernels across FlashAttention-2/-3/-4, DeepSeek DeepGEMM, and LinkedIn Liger: 1,180 proved correct, 66 unique previously-unknown bugs found.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md), [dualpipe](dualpipe.md)
**Related:** [../pre-training/_training-stability.md](../pre-training/_training-stability.md), [../quantization/fp8.md](../quantization/fp8.md)

---

## What it is

A verification pipeline for *shipped* GPU kernels. Prior formal GPU work verifies either hand-written DSL kernels or toy examples; TensorLean targets the compiled PTX of real FlashAttention / DeepGEMM / Liger kernels and the specs are written at the **tensor** level, so one spec covers every instance (varying tile sizes, dtypes, launch configurations) of the same kernel.

## How it works

Given a compiled PTX kernel and a tensor-level spec:

1. **Happens-before graph.** TensorLean constructs a symbolic happens-before graph over formalised PTX semantics. The graph captures *all* valid inputs, launch configurations, and concurrent schedules in a single symbolic run.
2. **Data-race freedom + termination.** Proved first, on the symbolic graph. This reduces the infinite set of concurrent executions to a finite, sequential representative.
3. **Functional correctness (reals).** A push/pull model computes PTX memory updates; SMT solvers prove these equal the spec over the reals.
4. **Round-off bounds (floats).** Inductive round-off bound inference lifts the real-valued correctness guarantee to the actual floating-point PTX the hardware executes.
5. **Scalability aids.** Tile-loop invariants are inferred automatically; proof goals are decomposed with user-provided assertion hints where the solver stalls.

PTX semantics and soundness proofs are mechanised in Lean 4.

## Why it matters

Kernel-level correctness is the floor below numerical stability: a wrong attention kernel corrupts whatever you build on top. TensorLean is the first tool to combine production coverage (2,078 instances across the three hottest kernel families in modern training) with a real correctness guarantee — and it is already catching 66 real bugs that developers had not found. For training stacks, this is a credible path toward *provably-correct* compute kernels under FP8/BF16 arithmetic.

## Gotchas & tricks

- Specs are tensor-level, not instance-level — write one spec, verify thousands of kernel instances. Writing the spec is the real work.
- Floating-point correctness is only as tight as the round-off bound; bounds that are too loose make the guarantee uninformative, bounds that are too tight stall the solver.
- The scalability path depends on tile-loop invariant inference plus user-supplied assertion hints; expect a small amount of per-kernel manual proof engineering.

## Sources

- Paper: *TensorLean: Formal Verification of Production GPU Kernels* — Qiang et al., 2026 — [arXiv:2612.05654](https://arxiv.org/abs/2612.05654)
- Code: https://github.com/TensorLean/TensorLean
- Project page: https://tensorlean.ai/
