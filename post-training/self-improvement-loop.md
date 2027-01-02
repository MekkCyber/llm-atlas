# Self-Improvement Loop (Generate-Select-Finetune)
*Depth — test-time self-improvement where a model imagines rollouts, self-labels the successful ones, and fine-tunes on them without new human data.*

**TL;DR:** A **self-improvement loop** is a closed test-time cycle: the model generates many candidate trajectories for an unseen task, its own discriminative head (or another verifier) picks the successful ones, and the model is fine-tuned on those selected trajectories. No teleop, no new labels, no new physical interaction. DreamOne (2027) applies this to unified world-action models, fine-tuning on *imagined videos* of success so VLAs can adapt to new tasks from zero action data.

**Prereqs:** [rejection-sampling.md](./rejection-sampling.md), [rlvr.md](./rlvr.md)
**Related:** [multimodal/README.md](../multimodal/README.md), [fine-tuning/README.md](./fine-tuning/README.md)

---

## What it is

The pattern is a three-step cycle run at test time or after initial training:

1. **Generate:** sample K candidate rollouts of the task — tokens, code, videos, action traces, depending on the modality.
2. **Select:** score each candidate with a verifier that lives inside or alongside the model. The verifier must be cheap and calibrated enough to produce a usable positive set.
3. **Finetune:** SFT on the selected positives, updating the base (or an adapter) in place.

Iteration is key: each cycle moves the generator closer to the verifier's notion of success, and a better generator produces a cleaner positive set on the next pass.

## How it works

Three design choices dominate:

- **Verifier source.** External (a human-labeled classifier, a reward model) vs. self (a head of the same model). Self-verifiers are cheaper but risk reward hacking when generator and verifier share failure modes.
- **Positive-set curation.** Top-k, threshold-based, or diversity-aware filtering. Coverage of the positive set matters more than size — a homogeneous positive set collapses exploration.
- **Update rule.** Vanilla SFT on positives is the simplest; some variants add rejection-sampling fine-tuning (RFT) weights or a KL penalty toward the base model to prevent collapse.

DreamOne instantiates this with a video world-model head as generator and a video-understanding head as verifier, both in one network. The positives are imagined success videos; SFT on those videos adapts the unified model to new tasks without action labels.

## Why it matters

Removes the human-data bottleneck. For VLAs specifically, it sidesteps the cost of teleop; more broadly, it shows that a model's *own* generative and discriminative capacities can close a supervised-learning loop. The pattern generalizes: code models (generate → unit-test → SFT), math models (generate → verifier → SFT), agents (rollout → self-judge → SFT).

## Gotchas & tricks

- Verifier/generator shared blind spots cause drift — the model gets confidently wrong. A calibrated external check every N cycles helps.
- Iterated cycles amplify mode collapse unless positive-set diversity is enforced.
- Works best when the verifier is easier than the generator (asymmetry argument behind RLVR and PRM).
- "Self-improvement" here is not RL — there are no negatives, no reward gradient. It is RFT / STaR-style bootstrapping.

## Sources

- DreamOne: Video-Only Dreaming Enables Self-Improving Unified World-Action Models — Zhang, Dong, He, et al., 2027 — [arXiv:2612.51192](https://arxiv.org/abs/2612.51192)
- Earlier influences (STaR, ReST, RFT) — noted in DreamOne's related work.
