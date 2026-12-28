# Recursive Self-Improvement (RSI)

*Taxonomy — agents that improve their own harness, prompts, or weights by iterating on themselves.*

**TL;DR:** A model fixed-at-the-weights can still *improve* by editing the code, prompts, and scaffolding around it — its **harness**. The 2026 cluster of RSI papers (RSIBench, Multivac-RSI, RSI-Galaxy) formalizes this as a loop: the model proposes a patch, a gate decides whether to keep it, the harness evolves. Variants differ along three axes — **what gets edited** (prompts / tools / control flow / weights), **what the gate measures** (training-task score, held-out score, held-out across domains), and **what the loop produces** (a better harness, or a distilled student model with the improvements baked in).

**Related taxonomies:** [../post-training/_rl](../post-training/_rl.md), [../post-training/_post-training](../post-training/_post-training.md)
**Depth files covered here:** [../evaluation/rsibench](../evaluation/rsibench.md)

---

## The problem

A frozen model is a fixed artifact: its pretraining + post-training is done, its weights are shipped, and you can't easily afford another training run. But the deployment *around* the model — the system prompt, the tool definitions, the control flow of an agentic loop, the retrieval setup — is cheap to iterate.

The question RSI asks: can the model itself drive that iteration? If a model has enough capability to diagnose its own failures and propose fixes to its own scaffolding, in principle you get a self-improving system without any gradient steps. This is a tractable near-term version of the broader "recursive self-improvement" question that otherwise invites intractable speculation.

What goes wrong naively:

- **Training-set reward hacking.** The model edits its harness to pass the training tasks specifically and gets no general improvement.
- **Harness drift.** Each patch adds complexity; after many rounds the harness is unmaintainable and quality degrades.
- **Loop instability.** A patch that locally helps in round $t$ interacts badly with a later patch in round $t+3$; the acceptance gate was greedy.

Every 2026 RSI variant is a different set of answers to these.

---

## The shared pattern

```
harness H_0  ──▶  model proposes patch Δ  ──▶  evaluate (H_t + Δ)  ──▶  gate accepts/rejects  ──▶  H_{t+1}
                                                                                    │
                                                                                    ▼
                                                                    (optional) distill traces → student weights
```

All three 2026 papers share:
- A **fixed base model** (weights don't change during the loop).
- A **patch channel**: the model edits code / prompts / tools.
- An **acceptance gate**: evaluate the patched harness, keep iff score goes up.
- A **loop budget**: fixed number of rounds or compute.

They differ in what they measure after the loop ends.

---

## Variants

| Variant | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| **[RSIBench](../evaluation/rsibench.md)** (UBC consortium 2026) | 5-round loop, accept iff training-task score up; score **held-out** across 4 domains (Terminal, Env-Learning, SWE, Science). | Evaluation protocol only — not a method. | Measuring whether a model is capable of harness-level RSI at all. |
| **Multivac-RSI** (Shanghai AI Lab 2026) — *no depth file yet* | Unify the loop and the gate into one *platform* that reparameterizes to each domain/device. | Cross-domain generality costs some per-domain quality. | Running RSI at scale with one engine rather than per-task bespoke loops. |
| **RSI-Galaxy** (KlingAI 2026) — *no depth file yet* | Three stages: evolve task-specific harnesses → scale across 10k+ MCP tasks → **distill** winning traces into a single student model. | Final product is weights, not a reusable harness. | Turning RSI into a data pipeline for a shippable student. |
| **Harness-trace distillation** (general) — *no depth file yet* | Treat the evolved harness's rollouts as supervised data for a smaller static model. | Student inherits harness quirks; capability ceiling is the teacher. | Any time you want to ship the RSI's product as weights, not as a harness. |

---

## How to choose

- **You want to know if a model can do RSI at all:** run [RSIBench](../evaluation/rsibench.md). It's an evaluation protocol, not a shippable system.
- **You want one platform to drive RSI across many environments:** Multivac-RSI style unified loop + gate.
- **You want the end product to be a static student model:** RSI-Galaxy style — use RSI as a data factory, then distill.
- **You have a well-scoped single domain (e.g. SWE only):** skip the "unified" machinery; a hand-crafted per-domain loop with a strict held-out gate is simpler and about as effective.

### Choosing the acceptance gate

- **Training-task gate only** (greedy): simplest, most prone to reward-hacking. Use only if you have a very large, diverse training pool.
- **Training + held-out gate**: reject patches that regress held-out score. Slows the loop but prevents overfitting.
- **Cross-domain gate**: require the patch not to regress *any* domain's held-out. Strictest; the real "generality" test.

---

## Adjacent but distinct

- **Classical RLHF / DPO / GRPO** change the weights. RSI (in this taxonomy) keeps the weights fixed and edits the surrounding system.
- **On-policy self-distillation** ([../post-training/on-policy-self-distillation](../post-training/on-policy-self-distillation.md)) trains on the model's own rollouts, but with a *privileged teacher*. Not RSI.
- **Agent prompt optimization** (DSPy, APE, etc.) is RSI at the prompt-only extreme — same loop structure, smaller patch surface. Could be treated as a special case of this taxonomy.
- **Online learning / continual fine-tuning** change weights during deployment. Orthogonal.

---

## Sources

- Paper: *RSIBench: Can AI Agents Improve Their Own Harnesses?* — Zhang, Cao, et al., 2026 — [arXiv 2612.41450](https://arxiv.org/abs/2612.41450).
- Paper: *Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate* — Chen, Lin, et al., Shanghai AI Lab, 2026 — [arXiv 2612.39353](https://arxiv.org/abs/2612.39353).
- Paper: *RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents* — Liu, Jiang, et al., KlingAI Research, 2026 — [arXiv 2612.41368](https://arxiv.org/abs/2612.41368).
