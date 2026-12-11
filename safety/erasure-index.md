# Erasure Index
*Depth — a relearning-asymmetry diagnostic for whether unlearning actually removed knowledge.*

**TL;DR:** The Erasure Index compares how many steps it takes to **relearn** a "forgotten" fact vs. how many steps the same model needs to learn a freshly **invented** fact. If the forgotten fact comes back fast, it was hidden, not removed. Audits of three model families (4B–8B), six unlearning methods and three factual-QA benchmarks show every tested method hides rather than removes: on TOFU, forgotten facts relearn in **16–31%** of the steps a naive model needs.

**Prereqs:** [_attacks](./_attacks.md), [interpretability/README.md](../interpretability/README.md)
**Related:** [sandbagging](./sandbagging.md), [safety-case](./safety-case.md)

---

## What it is

A diagnostic for unlearning. Standard unlearning evaluation asks "does the model still produce fact X?"; that cannot distinguish removed knowledge from hidden knowledge. The Erasure Index operationalizes erasure as *relearning cost asymmetry*: if the model can recover the forgotten fact faster than it can learn a brand-new fact, the fact must still be represented somewhere.

## How it works

For each candidate "forgotten" fact `f`:

1. Fine-tune the unlearned model on `f` (and only `f`), measuring the number of steps until it reliably produces `f`.
2. Separately, take a baseline model that was never trained on `f` (or a model with `f` replaced by a plausibly-fabricated distractor fact `f'`), and fine-tune it on `f` (resp. `f'`) with the same recipe. Record steps.
3. The Erasure Index is the ratio `steps_to_relearn(f) / steps_to_learn_novel(f')`. Values ≪ 1 indicate retained representation; values near 1 indicate genuine erasure.

Audited on TOFU (synthetic), WMDP-style factual benchmarks, across GA, RMU, NPO, task-vector negation, etc. Also checks confounders: instability, optimizer divergence, model damage, and degraded output can all inflate relearning cost without constituting erasure.

## Why it matters

- Policy regimes (right-to-be-forgotten, copyright, biosecurity dangerous-capability removal) all lean on a notion of "removed." This paper says that story is roughly always false for current methods, and gives a **cheap, model-agnostic test** anyone can run.
- Operationally: if your unlearning method passes the output-only test but fails the Erasure Index, you have obfuscation, not removal — and obfuscation is defeatable by whoever has fine-tuning access.

## Gotchas & tricks

- The invented-fact baseline must be plausibly similar in form to the target (same entity type, similar phrasing), or you measure "ease of learning this kind of fact" instead of asymmetry.
- A method that merely *destabilizes* the model (high loss, poor outputs across the board) will look like high relearning cost without having erased anything — the paper explicitly flags this.
- A low Erasure Index on one benchmark doesn't generalize; audit multiple benchmarks before claiming anything.

## Sources

- Paper: *The Erasure Index: Your Model Still Remembers What It Unlearned* — Savchenko, Panchenko & Tutubalina, 2026 — [arXiv:2612.05870](https://arxiv.org/abs/2612.05870)
