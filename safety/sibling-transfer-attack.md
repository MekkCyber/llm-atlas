# Sibling-Fine-Tune Transfer Attack
*Depth — black-box adversarial attack on a fine-tuned model via perturbations crafted on a public fine-tune sharing the same base.*

**TL;DR:** Fine-tuning from a shared public checkpoint leaves a *shared adversarial subspace*. An attacker crafts image perturbations on any public "sibling" fine-tune of the same base and transfers them to a private target with no queries and no access. Across six held-out targets, sibling-crafted perturbations flip a *majority* of initially correct decisions — far more than attacks from the shared ancestor, approaching white-box bounds. Gradient fusion across a bank of sibling models works against two commercial APIs.

**Prereqs:** [_attacks.md](_attacks.md), [../post-training/fine-tuning/README.md](../post-training/fine-tuning/README.md)
**Related:** [auto-obfuscation.md](auto-obfuscation.md), [character-encoding-obfuscation.md](character-encoding-obfuscation.md), [safety-case.md](safety-case.md)

---

## What it is

A transfer-attack class for *typed-decision models* — models adapted from a shared public checkpoint for high-stakes decisions (fraud, KYC, moderation, financial risk). The threat: attackers don't need the target's weights, outputs, or queries. They need only a *sibling* fine-tune derived from the same base, publicly available on model hubs. Perturbations crafted against the sibling transfer to the target with near-white-box efficacy.

## How it works

Classical adversarial-example transfer works but is weak: an attack crafted on model A transfers to model B at maybe 10-20% success. The sibling-transfer attack is different in regime:

1. **Shared base.** Attacker identifies the public base from which the target was fine-tuned (model cards, release metadata, or watermarks).
2. **Sibling selection.** Attacker picks a public fine-tune from the same base — any one from a hub. Call it `sibling`.
3. **Perturbation crafting.** Standard PGD or similar on `sibling`, targeting the input class the attacker wants to flip.
4. **Transfer.** Apply perturbation to the private target. Majority of initially-correct decisions flip.

Gradient fusion across many siblings sharply increases transfer robustness, and the authors report the fused attack working against two commercial APIs — i.e., models the attacker has no ability to inspect.

The underlying cause is structural: fine-tuning preserves most of the base's low-level feature subspace. Adversarial perturbations find directions in that subspace, which the siblings share. The target's fine-tune diverges in last-layer behavior but inherits the same vulnerable directions.

## Why it matters

Standard mental model for deploying a fine-tuned decision model: "the base is public, the fine-tune is private, so an attacker has nothing". This paper breaks that model. Any defender who ships a fine-tune of Llama/Qwen/Flux for sensitive decisions has to assume attackers can locate siblings and craft transferable attacks without any query budget. The paper calls for *lineage-aware defenses* — tracking which base a model derived from and whether known siblings cover the vulnerable subspace.

Adversarial training mitigates the attack *within* the training domain but has smaller and less-consistent effects elsewhere, so classic defenses are not a full fix.

## Gotchas & tricks

- **Not just image models.** The class generalizes to any input modality where gradient-based crafting is available — audio, structured text, embedding-space perturbations.
- **Harder on heavily-adapted targets.** LoRA fine-tunes are especially exposed (base left mostly intact). Full-fine-tune targets that move further from the base shrink but don't eliminate the shared subspace.
- **Defense direction.** Beyond adversarial training, candidate defenses include: distillation from the private target into a *different-base* student; noise augmentation at inference; lineage-aware ensembling.
- **Threat model for policy.** Organizations shipping decision models for sensitive use should treat "which base did we fine-tune from?" as security-relevant metadata.

## Sources

- Paper: *Cheap to Adapt, Easy to Attack: Shared Adversarial Vulnerabilities Across Typed Decision Models* — Yin & Shao (A*STAR CFAR), 2026 — [arXiv:2612.16507](https://arxiv.org/abs/2612.16507)
