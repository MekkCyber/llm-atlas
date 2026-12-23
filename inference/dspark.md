# DSpark drafter
*Depth — speculative-decoding drafter trained on SFT data + early rollouts, 2.38 acceptance length.*

**TL;DR:** The drafter used in INTELLECT-4's speculative decoding. Trained on a mix of the target model's SFT data and early RL rollouts. With 3 draft tokens per step, it reaches average acceptance length ~2.38 and raises overall throughput by 19%. Truncated sampling raises acceptance by a further 12% for a 6% net output gain.

**Prereqs:** [attention](../fundamentals/attention.md)
**Related:** [bidirectional-kv-transfer](bidirectional-kv-transfer.md), [intellect-4 case study](../case-studies/intellect-4.md)

---

## What it is

A small drafter network for speculative decoding of INTELLECT-4, in the EAGLE / Medusa family. The contribution is not a new drafter architecture but a specific recipe for training the drafter *in the same pipeline* as the main model, so that it tracks the model's distribution as RL moves it.

## How it works

Training recipe:

- **Mix of data sources**: (a) the main model's SFT corpus, (b) early rollouts from the model itself during RL. The rollouts matter — a drafter trained only on SFT data drifts out of distribution once the main model starts behaving differently under RL.
- **Draft length**: 3 tokens per step.
- **Truncated sampling**: at verification, candidates outside a truncation support are rejected early, raising acceptance for the ones that remain.

Serving:

- Average acceptance length ~**2.38** tokens per step (vs a ceiling of 3).
- Overall throughput improvement: **+19%**.
- Truncated-sampling trick: +12% acceptance → +6% net output gain (acceptance up, but a small cost from the truncation itself).

Co-exists with bidirectional KV transfer: only accepted-token KV is reused across turns, so draft-then-reject tokens don't contaminate the next turn's cache.

## Why it matters

- **Drafter drift under RL** is a real cost that many speculative-decoding deployments ignore. Training on RL rollouts specifically (not just SFT data) mitigates it.
- **The numbers are honest.** 2.38 / 3 average acceptance, 19% throughput — matches published EAGLE-class results, with the additional truncated-sampling trick unique to this stack.
- **Composition with other tricks** (bidirectional KV, R3) multiplies gains. The stack is designed to compose, not stack-rank individual tricks.

## Gotchas & tricks

- **Retraining cadence.** As the main model moves during long RL runs, the drafter must be re-trained or continually fine-tuned against newer rollouts.
- **Truncation vs quality.** Truncated sampling can bias verification toward high-probability continuations; the paper's +12% acceptance / 6% net suggests the tradeoff is favorable but not free.
- **Memory**: the drafter adds a smaller but non-trivial memory footprint on the decode node.
- **Draft length tuning.** 3 tokens is the reported sweet spot for this model; longer drafts raise acceptance ceiling but with diminishing returns.

## Sources

- Paper: *INTELLECT-4* — Prime Intellect Team — 2026 — [arXiv:2612.35428](https://arxiv.org/abs/2612.35428)
