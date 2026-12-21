# Elastic Test-Time Search Serving (Weir)
*Depth — SLO-aware serving layer that prunes test-time-search branches by per-program unit ranking, measuring cut quality by fidelity to the unloaded answer distribution.*

**TL;DR:** Reasoning-heavy LLM serving increasingly runs test-time *search* programs on top of a decoder — self-consistency, best-of-$N$, tree search, LLM-judge rerank. Current serving engines treat each search branch as an independent decode request and either accept queue blowup or drop whole requests. Weir (Cho et al., 2026) introduces a serving layer that elastically prunes a search's branches in priority order when the load exceeds the SLO, using each program's *own* ranking of units. Cut quality is scored against the *unloaded* answer distribution — a fidelity metric, not a task-accuracy proxy.

**Prereqs:** [README.md](README.md)
**Related:** [../post-training/reasoning/mcts.md](../post-training/reasoning/mcts.md) · [../post-training/reasoning/length-penalty.md](../post-training/reasoning/length-penalty.md) · [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md)

---

## What it is

A thin scheduling layer that sits between the user-facing API and the decoding engine. Each test-time search is represented as a program with (a) a set of *units* (branches of self-consistency, children of a tree node, candidates in best-of-$N$) and (b) a *unit ranking* exposed by the program itself — a partial order of which units are more worth keeping.

When load is low, Weir runs the full program. When load rises above an SLO threshold, Weir cuts the lowest-ranked units first and lets the serving engine finish only the survivors.

## How it works

- **Program API.** Each search exposes `enumerate_units() -> list[Unit]` and `rank(units) -> priority_list`. Weir asks the program what its units are and in what order to drop them.
- **SLO controller.** Weir watches queue depth + estimated time-per-unit and computes a budget per request. A request whose full program exceeds the budget has its unit list truncated by the ranking.
- **Fidelity metric.** For evaluation, Weir records the answer the program *would have* returned under zero load (full program) and the answer it does return under load (pruned program). The cut's quality is `fidelity = Pr(cut_answer == unloaded_answer)`, averaged over a validation set. Task accuracy is secondary — the service's job is to approximate what the user asked for.
- **Policy-judge independence.** The metric is defined per policy-judge pair but the pruning mechanism is program-generic; the same Weir controller works for self-consistency, best-of-$N$, and tree search without per-program tuning.

## Why it matters

- **A missing abstraction.** vLLM/SGLang schedule *decode requests*, not search programs. Weir is a strictly higher layer that gives operators a knob they cannot express at the decode-request layer.
- **Quality as a serving metric.** Fidelity to the unloaded answer distribution is operator-meaningful — it directly captures "did the user get what they would have gotten with no other load" — and is cheaper to evaluate than end-to-end task accuracy.
- **Measured gains.** Up to 2× SLO attainment across four search programs and six policy-judge pairs under load; further gains under time-varying load.
- **Composable with inference engines.** Weir does not require changes to vLLM/SGLang internals; it drives them as a black box.

## Gotchas & tricks

- **Only as good as the program's ranking.** If `rank()` produces a bad priority list (e.g. uniform random), Weir has nothing to prune by and degrades to request-level load shedding.
- **Fidelity ≠ accuracy.** A program that is wrong under no load can stay wrong under load with perfect fidelity. Pair the metric with an accuracy check in validation.
- **Static-load tuning drifts under adversarial traffic.** The controller's unit-time estimates are calibrated to recent traffic; abrupt distribution shifts (burst of long-CoT prompts) require an explicit reset or a conservative fallback.
- **MCTS-style programs have state.** Tree search accumulates partial state across levels; pruning a branch early means its sub-tree is also pruned. Weir treats the program-provided ranking as authoritative for this — complex trees need `rank()` to account for sub-tree value.

## Sources

- Paper: *Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs* — Cho, Lim, Choi, Ye, Gwak, Lee, Kwon, KAIST (+ Georgia Tech), 2026, [arXiv 2612.28028](https://arxiv.org/abs/2612.28028). Four search programs, six policy-judge pairs, up to 2× SLO attainment.
