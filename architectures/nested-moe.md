# Nested-MoE
*Depth — turn one pretrained MoE into a family of smaller sub-models that share experts.*

**TL;DR:** A post-hoc procedure that produces a *nested* family of MoE checkpoints from a single pretrained MoE — each smaller model keeps a strict subset of the parent's experts, intact. So one training run covers many inference-time memory budgets (edge GPU, single node, cluster) instead of pretraining a fresh MoE at each size.

**Prereqs:** [_moe](_moe.md), [deepseek-moe](deepseek-moe.md)
**Related:** [capacity-factor](capacity-factor.md), [gated-mlp](gated-mlp.md)

---

## What it is

MoE models carry all their experts in memory, even the ones that rarely fire for a given workload. So an 8×22B MoE and a 4×22B MoE don't share a checkpoint, and providers must pretrain a separate MoE per memory tier. Nested-MoE is a two-stage, mostly-post-training method that turns a single pretrained MoE into a *prefix-nested* family: for every target sub-model size $k < N$, the sub-model is the parent minus some $N - k$ experts per layer, and the retained experts' weights are unchanged.

The result is one checkpoint that serves many budgets, with a quality curve that stays close to size-matched baselines.

## How it works

**Stage 1 — per-layer expert ranking (no weight changes).**
For each MoE layer, score experts by a utility signal (activation frequency plus contribution-to-loss on a held-out mixture). Sort experts so that any prefix of length $k$ is the sub-model's expert set at that budget. No weights move in this stage; the result is just a permutation.

**Stage 2 — verifier-protected joint distillation.**
Jointly distil the parent and all nested sub-models in one pass. For each training step, sample a budget $k$, run the sub-model forward, and match the parent's hidden states and output distribution. A *verifier* evaluates whether the proposed update would regress the parent on a held-out set; if it would, the update is rejected. This guards the parent's quality while recovering the sub-models'.

Routing logic is unchanged at inference: the router is restricted to the retained expert indices. Top-$K_r$ is clipped when $k < K_r$.

## Why it matters

Three concrete wins:

- **Deployment flexibility.** One model artifact spans edge → datacenter. Picking a sub-model is a config change, not a new training run.
- **Compute amortization.** The expensive pretraining is paid once; distillation to smaller budgets is far cheaper than retraining.
- **Expert interpretability.** The utility-sorted expert ordering gives a usable proxy for "which experts the model relies on" — useful for pruning, routing audits, and specialization analysis.

Closest prior art is Matryoshka representation learning (nested embeddings) and ordered-dropout; Nested-MoE extends the "one model many budgets" idea to the place it actually bites — expert memory.

## Gotchas & tricks

- **Router drift at small $k$.** When the retained expert set is small, the parent's router distribution is heavy-tailed on dropped experts. The distillation objective must include a router-matching term or small sub-models collapse to a few experts.
- **Verifier gate is load-bearing.** Without it, joint distillation of many sub-models can degrade the parent. The gate rejects maybe 10–20% of steps in practice.
- **Not a free lunch at the small end.** The smallest sub-models still lag a size-matched from-scratch MoE on domain-heavy tasks; the gap is small on general benchmarks and larger on specialist ones.
- **Doesn't help all-to-all cost.** The sub-model has fewer experts, but the routing and communication pattern is the same per layer — so throughput gains mostly come from reduced expert memory, not reduced bandwidth.

## Sources

- Paper: *Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE* — Cheng, Ye, Rong, Yu, Zou, Chen, 2026 — [arXiv:2612.37744](https://arxiv.org/abs/2612.37744)
- Related: Matryoshka Representation Learning — Kusupati et al., 2022 — the nested-embedding precursor.
