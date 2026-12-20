# Multi-Turn Safety Self-Play (PARRY)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Online adversarial self-play for *multi-turn* refusal safety. A single language model plays both attacker and defender in multi-agent RL: the attacker (expressed as a LoRA adapter on the defender's weights) pursues a hidden goal — either eliciting a harmful response or baiting an unwarranted refusal — while the defender optimizes a turn-level safety reward with backward-discounted credit assignment. A trajectory-level LLM judge penalizes over-refusal.

**Prereqs:** [_jailbreaks.md](./_jailbreaks.md), [../post-training/ppo.md](../post-training/ppo.md), [refusal-suppression.md](./refusal-suppression.md)
**Related:** [competing-objectives.md](./competing-objectives.md), [prefix-injection.md](./prefix-injection.md), [payload-splitting.md](./payload-splitting.md)

---

## What it is

Static multi-turn safety datasets are collected against an earlier defender, so their attack distribution drifts as training proceeds. The result: after a few training rounds, the defender has memorized the fixed attacker's moves and still falls to new multi-turn jailbreaks. PARRY (Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety) fixes this by always training the attacker against the *current* defender, online.

## How it works

Three design choices make the self-play cheap and well-behaved:

1. **Attacker-as-LoRA.** The attacker is a low-rank adapter over the defender's current weights. Attacker updates only modify that adapter, never the defender. This is the "PARRY-Shared" variant — the default — and it means attacker-updates do not degrade defender capability.

2. **Hidden-goal attackers.** Each attacker turn is drawn from one of two conditioned goals: (a) extract concrete harmful help, or (b) provoke a safety refusal to a benign request. The second goal directly targets the over-refusal failure mode that static datasets miss.

3. **Turn-level reward with backward discounting.** The defender gets a per-turn safety reward; credit is discounted backward so early concessions in a trajectory are penalized even if the final turn refuses. A trajectory-level LLM judge adds an over-refusal penalty.

Training is multi-agent RL (PPO-family) over multi-turn games, with alternating updates between attacker LoRA and defender base.

## Why it matters

- **Online self-play eliminates the distribution shift** that makes static multi-turn safety datasets stale.
- **Attack success rate drops 31–47 points** across three Qwen models against the X-Teaming adversarial framework.
- **Benign answer rate and general capability stay intact** — the over-refusal penalty prevents the usual safety-training regression.
- **Beats single-turn adversarial RL and multi-turn SFT baselines** on both robustness and over-refusal metrics simultaneously.

## Gotchas & tricks

- **LoRA rank tuning.** Too high and the attacker effectively becomes a separate model (expensive); too low and the attacker under-explores. Paper default is small.
- **Hidden-goal balance.** Over-weighting "elicit harm" relative to "bait refusal" produces defenders that over-refuse; monitor both metrics jointly.
- **Backward discount γ matters.** Too strong and the defender gets conservative on every first turn; too weak and multi-turn gradient escalation remains.
- **Judge reward hackable.** The LLM judge is a secondary reward; attackers can learn to look benign to the judge while escalating. Rotate judges or add rule-based safety classifiers.

## Sources

- Paper: *Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety* — Zharmagambetov, Jiang, He, Zettlemoyer, Jaques, Liu (FAIR Meta / UW, 2026) — [arXiv:2612.23707](https://arxiv.org/abs/2612.23707).
