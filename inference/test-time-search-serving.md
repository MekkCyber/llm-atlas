# Test-Time Search Serving (Weir)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A serving layer for **test-time search** workloads — best-of-N, tree search, verifier-guided decoding — that adapts each request's search budget to the current cluster load under a *quality-aware SLO* (a request counts as served only if its answer is both correct and on time). One load-dependent threshold admits search units in value order across the fleet. Bounds SLO loss via a **fidelity** criterion — overlap between served and program-alone answer distributions — with no labels or judge scores at admission. Introduced by Weir (KAIST / GT, 2026).

**Prereqs:** [README.md](./README.md), [../post-training/reasoning/mcts.md](../post-training/reasoning/mcts.md), [../post-training/reasoning/orm.md](../post-training/reasoning/orm.md)
**Related:** [../post-training/reasoning/prm.md](../post-training/reasoning/prm.md)

---

## What it is

Modern inference-time search programs — best-of-N with a verifier, MCTS over reasoning steps, prefix-tree expansion — do not fit the "one generation per request" model that vLLM / SGLang serve efficiently. Each *request* is a search tree with a variable budget: more rollouts give a better answer but take longer. The optimal budget shrinks as load rises. Fixed-budget programs miss deadlines under load; unlimited-budget programs stall the queue.

## How it works

### Quality-aware SLO

A request succeeds if its final answer is correct **and** returned before the deadline. Latency alone is insufficient — a timely wrong answer is still a failure.

### The admission layer

Weir sits between the search program and the inference engine. Each search decomposes into **units** (rollouts, tree nodes, candidate expansions). Weir assigns each unit a **value** — not from labels or judge scores, but from a fidelity bound (see below) — and admits units in value order, globally across all in-flight requests. A single **load-dependent threshold** cuts the long tail.

### Fidelity bound

**Fidelity** = overlap between the answer distribution Weir serves and the distribution the search program would serve if run alone (unloaded). Bounds the possible SLO-correctness loss: if fidelity is high, Weir's answer distribution is close to the program's native one, so SLO correctness can drop at most by the fidelity gap. Weir uses a fidelity budget (loss tolerance) to set the admission threshold — no per-request labels, no judge scores at admission.

### Per-unit, not per-request

Scheduling at the unit granularity is the key move: two requests that each need 16 rollouts can be interleaved finer than two requests of 16-rollouts-each scheduled whole.

## Why it matters

Test-time compute is the current scaling frontier (long-CoT, best-of-N, verifier-guided decoding). Production serving stacks treat each inference call as a single generation. Weir is the first serving-layer answer to "how do I schedule across requests when each request is itself a search tree."

Results:
- **Up to 2×** SLO attainment vs. existing systems under load across 4 search programs × 6 policy–judge pairs.
- Beats the best fixed budget in hindsight by **1.7 pts** under request-rate variation and **2.2 pts** under work-per-request variation.
- Coordination overhead: ≤ **0.37%** of each search step's critical path.

If the fidelity bound holds up, this is the test-time-compute analogue of what vLLM did for raw decoding.

## Gotchas & tricks

- **Fidelity is a bound, not an achieved quality.** Models with sharp, mode-collapsed answer distributions have high fidelity but low answer diversity; the SLO guarantee still holds but the program loses some of its native quality.
- **Unit granularity choice.** Too coarse ⇒ poor interleaving; too fine ⇒ coordination overhead swamps the gains. Weir hits ≤0.37% because unit = one rollout, not one token.
- **Judge-dependent values** are not admission-time — admission uses fidelity only. Judges still run on the final set to pick the served answer. Mixing them at admission re-introduces the judge's noise into the schedule.
- **Policy–judge fit matters.** Weir works best when the verifier/judge tightly matches the policy's distribution; mismatched pairs show smaller gains.
- **Unmodified program/engine contract.** Weir is a layer on top — no changes needed to the search program or to the inference engine. Important for deployment.

## Sources

- Paper: *Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs* — Cho, Lim, Choi, Ye, Gwak, Lee, Kwon, KAIST / Georgia Tech, 2026 — [arXiv:2612.28028](https://arxiv.org/abs/2612.28028).
