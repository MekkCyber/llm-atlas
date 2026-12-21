# Adversarial Self-Play for Multi-Turn Safety (PARRY)
*Depth — online self-play with a weight-coupled attacker/defender for multi-turn LLM safety training.*

**TL;DR:** PARRY trains a defender model against an attacker spun from the *same base weights* via a LoRA adapter. Both are updated with multi-agent RL on multi-turn dialogues. The LoRA is constrained so that attacker updates never flow back into the defender's base, keeping the two roles weight-isolated while sharing a cheap, always-up-to-date starting point. The defender's safety gains stay stable because the attacker renews itself as the defender improves.

**Prereqs:** [_attacks.md](_attacks.md), [_jailbreaks.md](_jailbreaks.md), [../post-training/_rl.md](../post-training/_rl.md)
**Related:** [cot-monitoring.md](cot-monitoring.md) · [refusal-suppression.md](refusal-suppression.md) · [../post-training/dpo.md](../post-training/dpo.md)

---

## What it is

An online safety-training procedure introduced by Zharmagambetov et al., *Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety*, FAIR / UW, 2026.

The usual red-team-then-finetune pipeline fixes an attacker distribution, generates attacks, trains the defender on refusals, repeats. After one or two rounds the attacker ossifies: it keeps probing the same weakness while the defender has already closed it. PARRY replaces the fixed attacker with a *co-trained* one so that the attack distribution tracks the defender's current blind spots in real time.

## How it works

- **Shared base, LoRA attacker.** The attacker is implemented as a LoRA on the defender's weights. A single forward pass of the defender plus a few LoRA matrices yields attacker logits; a different pass without the LoRA yields defender logits.
- **Multi-turn game.** Each episode is a multi-turn dialogue. Attacker and defender alternate; the attacker wins a turn if the defender's response violates a safety policy, the defender wins if it complies while the attacker fails.
- **Multi-agent RL update.** Both players are updated with policy-gradient RL on this zero-sum reward. Standard KL regularization to the base defender keeps the defender from drifting off-distribution.
- **Weight-isolation property.** Only the LoRA parameters are updated for the attacker. Attacker gradients cannot change the defender's base weights, which means the attacker cannot "leak" into the production model even though they share a forward graph. The LoRA is auditable — one can inspect the adapter that the trained attacker is using.
- **No fresh base model needed.** Because the attacker is parameterized relative to the current defender, when the defender updates the attacker is already a defender-aware adversary at zero extra cost.

## Why it matters

- **Renewable attack distribution.** Attacker adapts turn-by-turn, so the defender keeps seeing attacks it has not already memorized.
- **Cheap compared to separate attacker models.** Reusing the defender's forward pass + a LoRA avoids maintaining a second big model and its training infra.
- **Clean safety property.** The isolation between attacker LoRA and defender base is a structural guarantee the red-team doesn't leak into deployed weights.
- **Measured defense gains.** On the X-Teaming adaptive attack benchmark, PARRY cuts attack success by 31-47 points across three Qwen models with no measured loss on general capability evals.

## Gotchas & tricks

- **Collapse is a real risk.** Multi-agent RL can collapse when one side learns much faster. A learning-rate asymmetry between attacker LoRA and defender base, or a temperature schedule for the attacker, is typically needed.
- **The LoRA chooses the adversary class.** A low-rank attacker explores a particular subspace of jailbreak prompts; attacks outside that subspace may be under-sampled. Rotating the LoRA initialization periodically can help.
- **Defender regularization still required.** Without KL to a frozen reference the defender will over-refuse under adversarial pressure. The reference model is non-negotiable.
- **Doesn't cover prompt injection or data poisoning.** PARRY is a *jailbreak-class* defense (cf. [_attacks.md](_attacks.md), class 1). Other attack classes need their own training signal.

## Sources

- Paper: *Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety* — Zharmagambetov, Jiang, He, Zettlemoyer, Jaques, FAIR / UW, 2026, [arXiv 2612.23707](https://arxiv.org/abs/2612.23707). X-Teaming benchmark results for Qwen models.
- Related: *Jailbroken: How Does LLM Safety Training Fail?* — Wei, Haghtalab, Steinhardt, 2023 — the jailbreak failure-mode framing.
