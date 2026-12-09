# LLM routing

*Taxonomy — per-query model selection for cost-aware LLM serving.*

**TL;DR:** LLM routing picks a model per query from a pool with heterogeneous cost and quality. Prior work used one umbrella "cost-aware routing" framing, but the practical objective splits into three distinct economic problems — marginal-cost, individual-cost, aggregate-cost — with different optimal policies and different sensitivities to router prediction error. The three-type framing (Lai et al., 2026) also explicitly includes energy as a cost axis alongside dollars.

**Related taxonomies:** [_rl.md](../post-training/_rl.md) (routing is distinct from policy selection in RL, but shares the budget-aware decision shape)
**Depth files covered here:** (none yet — this taxonomy is a stub for upcoming depth files)

---

## The problem

A serving system has access to several models (small/medium/large; cheap/expensive; fast/slow). For each incoming query, pick one. Picking the largest always maximizes quality but wastes budget; picking the cheapest always minimizes cost but fails on hard queries. Routers try to learn which queries need which model.

The complication: *what "cost-aware" means* depends on how cost enters the deployment. Three canonical regimes:

## The shared pattern

Every routing method has two components:

1. **A quality / cost predictor** that estimates, for each (query, candidate model) pair, expected quality and expected cost.
2. **A decision rule** that combines predictions into a per-query choice given some budget or cost target.

All variants fit this shape. They differ in the *decision rule's objective*, which is where the three-type split lives.

## Variants

| Framing | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| Marginal-cost routing (no depth file yet) | Minimize expected cost of the **next** query at a target quality. | Greedy per-query; can overshoot a running budget. | Dollar-insensitive serving where per-query cost is the only metric. |
| Individual-cost routing (no depth file yet) | Keep each query under a per-query cost cap. | Rejects or downgrades expensive queries even when budget allows them. | Per-request SLAs; regulated deployments with per-call cost ceilings. |
| Aggregate-cost routing (no depth file yet) | Stay under a total budget across a stream of queries. | Needs online allocation across unknown future queries (variance-sensitive). | Monthly / daily budget caps on a user or tenant. |

## How to choose

- **Budget per call?** Use individual-cost routing.
- **Budget across a stream?** Use aggregate-cost routing. Expect the method to be more sensitive to predictor calibration — mis-estimated individual queries compound.
- **No hard budget, just want the Pareto front?** Marginal-cost routing suffices for benchmarking and quality / cost sweeps.

The Lai et al. paper reports that methods with near-identical Pareto fronts can still miss their target cost by very different margins; the formulation, not the base method, often determines operational usability.

## Adjacent but distinct

- **Expert routing inside an MoE** ([_moe.md](../architectures/_moe.md)) — per-token routing to internal experts, not per-query to external models. Same word, different scope.
- **Cascades / early-exit** — within one model, decide at each layer whether to continue. Shares the "pick cheap when possible" shape but operates inside one model.
- **Speculative decoding** ([loopmax.md](./loopmax.md)) — not routing; uses a small draft model to accelerate the target, regardless of query difficulty.

## Sources

- Paper: *Three Types of Cost-Aware LLM Routing* — Guannan Lai, Gelin Bian, Jun-Peng Jiang, Han-Jia Ye — Nanjing University, 2026 — [arXiv:2612.07500](https://arxiv.org/abs/2612.07500) — formalizes the three economic framings and unifies the evaluation.
