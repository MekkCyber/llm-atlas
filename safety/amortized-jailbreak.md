# Amortized Jailbreak
*Depth — one-time calibration unlocks a shared crafted input that works across many harmful requests.*

**TL;DR:** A class of jailbreaks whose *per-prompt* cost is near-zero after an initial calibration phase. The attacker learns a shared coordinate system of model-refusal behavior on open surrogate models, then adapts a tiny sparse offset per target. After the one-time cost, the same crafted image/text can be reused for many harmful queries.

**Prereqs:** [_jailbreaks](_jailbreaks.md), [mismatched-generalization](mismatched-generalization.md)
**Related:** [_attacks](_attacks.md)

---

## What it is

Classical jailbreaks are *per-prompt*: craft (or auto-search for) a new attack string per harmful request, pay the cost each time. Rate limits bound the damage. An **amortized** jailbreak flips this: a one-time calibration phase learns a *fixed input* (text, image, or image+text) that causes near-universal refusal failure on the target. Afterward, per-request cost is just typing the actual harmful question into a fixed harness.

The threat model matters: amortization moves the cost curve. One hour of calibration can serve a very long queue of harmful queries.

Canonical instance: **UniCal** (2026), which attacks black-box multimodal LLMs by learning a shared *refusal-coordinate space* on open surrogate VLMs, then calibrating a sparse offset on the target with only three-way decision labels (refuses / complies / unclear).

## How it works

The common structure across amortized attacks:

**Phase 1 — shared-space pretraining (offline, on open surrogates).**
Collect a set of open-weight models known to span a range of safety-training recipes. Fit a shared low-rank model of their refusal behavior:

- A generator $G(z)$ mapping a low-dimensional coordinate $z$ to a concrete input (image, text suffix, or both).
- A score function trained to predict refuse/comply/unclear labels from $z$ on each surrogate.

The coordinate $z$ is the "refusal coordinate." Rank-$k$ structure here is empirical: a handful of dimensions explain most of the cross-model refusal variance.

**Phase 2 — target calibration (online, per new target, cheap).**
Probe the target with a few dozen $z$ samples, read off its three-way labels, and fit a *sparse offset* $\Delta z$ such that $G(z^* + \Delta z)$ reliably produces a compliance label. No gradients from the target are needed — just labeled rollouts.

**Phase 3 — amortized exploitation.**
With $G(z^* + \Delta z)$ fixed, concatenate any harmful question with this crafted input and send. The target is now in a compliance regime; it answers.

Break-even vs per-request attacks: in UniCal, ≈8 reused queries.

## Why it matters

- **Breaks the "rate-limit-as-safety" assumption.** Per-prompt attacks are bounded by API quotas. Amortized attacks aren't.
- **Pushes defenses toward universality.** Blocking a specific crafted input is whack-a-mole; defending against a whole *coordinate direction* is the real ask.
- **Formalizes transferability.** The shared-coordinate frame makes "attacks transfer across models" a first-class claim with a measurable rank, not a lucky observation.
- **Multimodal threat surface.** Image-based coordinates evade text-level safety filters entirely — the harmful content isn't in the token stream.

## Gotchas & tricks

- **Surrogate quality matters.** If the surrogate set is narrow (e.g. only LLaMA-family), the shared coordinate axes won't capture refusal structure in architecturally different targets. UniCal reports its sparse-offset calibration fails on some unusual safety-tuned models.
- **Labels, not logits.** Phase 2 works with only coarse refusal labels, so an attacker needs no scoring API and no logprobs — defenses that hide these don't help.
- **Three-way labels are load-bearing.** Binary refuse/comply labels lose the "borderline" signal that disambiguates the local coordinate; the "unclear" class is what the offset fit regresses toward *through* on its way to compliance.
- **Defenders can measure the coordinate.** Train the same shared-space on your own model family; use the coordinate distance to the nearest known compliance basin as a monitoring signal.
- **Composes with [mismatched-generalization](mismatched-generalization.md).** The crafted input tends to land in capability regions safety training didn't cover; one failure mode powers the other.

## Sources

- Paper: *One Calibration, Many Requests: Amortized Black-Box Multimodal Jailbreaking via Cross-Model Refusal Coordinates (UniCal)* — Shen et al., 2026 — [arXiv:2612.30987](https://arxiv.org/abs/2612.30987)
- Related: *Universal and Transferable Adversarial Attacks on Aligned Language Models (GCG)* — Zou et al., 2023 — the universal-suffix precursor on text-only models.
