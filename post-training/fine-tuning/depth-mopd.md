# Depth-MOPD
*Depth — multi-teacher on-policy distillation that supervises intermediate layers with dynamic per-step layer selection.*

**TL;DR:** Standard multi-teacher on-policy distillation (MOPD) consolidates several RL specialists into one student using *final-layer* supervision only. Depth-MOPD (Liu et al., 2026) observes that RL specialists diverge most from their shared base model at middle layers, so final-output distillation discards the richest supervision signal. It computes hidden-state matching losses across the full depth of every teacher, then at each training step picks the subset of layers with the highest current student loss and distills from those. Across two families and three scales the student recovers ~90% of the base-to-specialist gap, and dynamic depth beats full-depth supervision at 39.7% less compute.

**Prereqs:** [../_rl.md](../_rl.md), [../grpo.md](../grpo.md)
**Related:** [../rejection-sampling.md](../rejection-sampling.md) · [../../pre-training/mid-training.md](../../pre-training/mid-training.md)

---

## What it is

A distillation recipe for the common post-training pattern: a shared base model is fine-tuned into several RL *specialists* (e.g. one GRPO run per domain — math, code, instruction-following), and the deployment target is a single student that approximates all of them. On-policy distillation generates student rollouts and matches each to the corresponding teacher's response-level logits.

Depth-MOPD changes two things: *where* the matching signal is read (every layer, not just the top), and *which* layers' signals are used (dynamically, student-loss-driven).

## How it works

Let $B$ be the base model with $L$ layers, each specialist $T_k$ ($k = 1, \ldots, K$) a fine-tune of $B$, and $S$ the student (also initialized from $B$). On a rollout $o$ drawn from $S$, Depth-MOPD computes:

1. **Per-layer hidden states** for the student and every teacher: $h^S_\ell(o), h^{T_k}_\ell(o)$ for $\ell = 1, \ldots, L$.
2. **Layer-wise matching losses** $\mathcal{L}_{k,\ell} = \lVert h^S_\ell(o) - h^{T_k}_\ell(o) \rVert^2$ (or a projection thereof) for the teacher $T_k$ assigned to the current rollout's domain.
3. **Dynamic layer selection.** Pick the top-$m$ layers by current $\mathcal{L}_{k,\ell}$ and sum those losses into the step's training objective; discard the rest.

$m$ is a small constant (single-digit). Teacher assignment can be per-batch or per-rollout; the paper routes based on the prompt's domain label.

Because selected layers shift step-to-step, the student is pushed to close *whichever* representational gap is currently largest, instead of spreading gradient evenly across depth. The base $B$ is the implicit reference — early layers of all specialists usually look like $B$'s, so matching there is near-free and the dynamic rule naturally skips them.

## Why it matters

- **Signal is concentrated in the middle.** RL post-training redistributes weight mostly in middle layers; supervising only the final layer loses the signal.
- **Compute savings.** Full-depth MOPD supervises every layer at every step. Dynamic selection matches full-depth quality at 39.7% less training compute in the paper's report.
- **Consolidates specialist stables cleanly.** Teams that run a GRPO specialist per domain can collapse the stable to a single serving target without retraining from scratch.
- **Base-to-specialist gap recovery.** ~90% of the gap recovered across two families and three scales means the deployment degradation from distillation is small.

## Gotchas & tricks

- **Projection matters.** Student and teacher hidden-state dimensions must match; when distilling across sizes, a small projector per layer is needed and its initialization affects which layers the dynamic rule picks early on.
- **Dynamic selection can starve layers.** If a particular layer's loss stays below the top-$m$ threshold for many steps it never updates. A small floor (randomly include one non-top layer per batch) avoids this.
- **Teacher count scales linearly.** Depth-MOPD needs teacher forward passes to read $h^{T_k}_\ell$. With many specialists, KV-caching teacher activations amortizes cost.
- **Dropped specialists stay dropped.** Any domain whose specialist is absent from the teacher set is at best base-level after distillation. The student inherits the specialist coverage, not more.

## Sources

- Paper: *A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth* — Liu, Cheng, Yu, Li, Li, HK PolyU / SCU / SJTU / Huawei, 2026, [arXiv 2612.28238](https://arxiv.org/abs/2612.28238). Two families × three scales; 39.7% compute savings vs full-depth MOPD.
