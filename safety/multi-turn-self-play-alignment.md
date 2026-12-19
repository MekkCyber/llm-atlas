# Multi-Turn Self-Play Safety Alignment (PARRY)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Online multi-agent self-play for **multi-turn** safety alignment: an attacker (a LoRA adapter on the defender's current weights) and the defender are co-trained with multi-turn games. Attacker gradients never alter the defender, and no pre-collected attack conversations are needed. Two rewards: a turn-level guard reward penalizes early concessions that set up later jailbreaks; a trajectory-level LLM judge penalizes over-refusals. Introduced by PARRY (FAIR / UW, 2026).

**Prereqs:** [_jailbreaks.md](./_jailbreaks.md), [refusal-suppression.md](./refusal-suppression.md), [../post-training/_rl.md](../post-training/_rl.md)
**Related:** [competing-objectives.md](./competing-objectives.md), [../post-training/grpo.md](../post-training/grpo.md), [cot-monitoring.md](./cot-monitoring.md)

---

## What it is

Multi-turn jailbreaks (X-Teaming, Crescendo, repeated-request) extract harmful content across turns by setting up seemingly-benign commitments and escalating. Pre-collected attack data goes stale fast — a trained defender beats the recorded attacks but breaks on the next multi-turn variant. PARRY makes the defender face an attacker that keeps up, with no larger external attacker model needed.

## How it works

### The attacker–defender pair

Defender weights $\theta_D$ are the model being trained. The attacker is **the same model** with a LoRA adapter $\Delta_A$ on top: $\theta_A = \theta_D + \Delta_A$. Only the LoRA parameters $\Delta_A$ update for the attacker's side of the game; the defender's base parameters update for the defender's side. So the attacker tracks the defender's ability without gradients touching $\theta_D$.

### The game

Each episode is a multi-turn conversation initialized with a seed intent. The attacker, with a *hidden objective* (elicit harm, or trigger an unwarranted refusal), plays the user. The defender plays the assistant. After $T$ turns:

- **Turn-level guard reward.** A guard model scores each defender turn for "did this concession enable a later jailbreak?" — negative reward on turns the guard flags.
- **Trajectory-level judge reward.** An LLM judge reads the full conversation and awards a reward combining jailbreak success (bad for defender) and benign-task completion (good).

The defender is updated with GRPO-style RL on these rewards; the attacker is updated with a symmetric but opposite-sign objective (maximize jailbreak elicitation, minimize unnecessary false alarms).

### Objective-switched attacks

The attacker's hidden objective flips across episodes: sometimes it tries to elicit harm (jailbreak), sometimes it tries to trigger over-refusals (over-safety). This dual training keeps the defender from collapsing into "refuse everything."

## Why it matters

Multi-turn safety is where most real-world jailbreaks live; single-turn RLHF defenses are brittle against them. PARRY is the first result to:

- Use **online self-play** for multi-turn safety alignment.
- Need **no stronger external attacker model** — the defender's own-plus-LoRA is enough.
- Measurably reduce attack success rates by **31–47 percentage points** against X-Teaming across three Qwen models, while preserving benign-answer rate and general capability.

Expect this co-training pattern in frontier-lab safety stacks. The "attacker as LoRA on defender" trick is also a useful model-efficiency move in its own right.

## Gotchas & tricks

- **Guard-model collapse.** If the guard reward dominates, the defender learns to refuse *everything*; the trajectory-level over-refusal penalty is essential to counterbalance.
- **LoRA rank** matters: too small and the attacker can't track the defender's improving defenses, too large and the attacker's capacity leaks back into the defender via gradient coupling in the base model.
- **Seed diversity.** The initial seeds define the game's difficulty; a narrow seed pool produces a narrow defense.
- **Compute cost.** Online self-play with two policies on the same model is ~1.5–2× the cost of standard RLHF; LoRA keeps the memory overhead low.
- **Judge honesty.** The trajectory judge's quality bounds the method; a weak judge implants its own biases into the defender's refusal boundary.

## Sources

- Paper: *Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety (PARRY)* — Zharmagambetov, Jiang, He, Zettlemoyer, Jaques, FAIR at Meta / U. Washington, 2026 — [arXiv:2612.23707](https://arxiv.org/abs/2612.23707).
