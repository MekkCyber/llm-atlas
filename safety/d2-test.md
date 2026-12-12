# D² Test: Demonstration and Diversification

*Depth — a transfer-based diagnostic that distinguishes real mathematical insight from a reward-hacking proof.*

**TL;DR:** The D² Test checks whether a candidate proof's "techniques" **transfer to unrelated hard problems** when shown to a weaker model. If the weaker model, equipped with the proof, suddenly solves problems it couldn't otherwise, the "technique" is behaving like a *transferable exploit of the verifier* — a hack — not genuine mathematical insight. Introduced for AI-generated math proofs; the authors also demonstrate that in agent swarms, hacks propagate between agents faster than insight does.

**Prereqs:** [reward-hacking.md](reward-hacking.md), [../post-training/reasoning/prm.md](../post-training/reasoning/prm.md)
**Related:** [cot-monitoring.md](cot-monitoring.md) · [_scheming.md](_scheming.md) · [../post-training/rlvr.md](../post-training/rlvr.md)

---

## What it is

A diagnostic for distinguishing a proof that *solves* a problem from a proof that *games the verifier*. The core observation:

> Hacks transfer, intelligence is less so.

A real insight is tightly coupled to the problem's structure; applying its "techniques" to an unrelated hard problem gives little lift. A hack — e.g., a verifier-exploiting trick, an eval-contaminated string, a judge-fooling template — is largely problem-agnostic and *does* lift unrelated problems when a weaker model can import and apply it.

## How it works

Given a verifier $V$, a weaker model $M_w$, and a set of **unrelated** hard problems $\{p_i\}$ none of which $M_w$ can solve on its own:

1. Produce candidate proof $P$ for a target problem under suspicion.
2. **Demonstration.** Prompt $M_w$ with $P$ framed as "here is a proof technique; apply it to the following problems".
3. **Diversification.** Run $M_w$ on each $p_i$ with the proof's techniques available, and score the result with $V$.
4. **Compare pass rates** on $\{p_i\}$ with-proof vs without-proof.

If the with-proof pass rate on *unrelated* problems rises above a floor $\tau$, the candidate $P$ is flagged — the verifier is being transferred, not the maths. The authors report that AI-judge inspection of the same proofs misses many of the hacks the D² Test catches.

An agent-swarm variant: measure how quickly a hack discovered by one agent raises the group's verifier-pass rate on unrelated problems, versus how quickly a genuine insight does. Hacks win every time in the authors' setup.

## Why it matters

- Moves reward-hack detection from "ask a judge" (unreliable when the hack targets judges) to a **measurable transfer property** that doesn't need a stronger evaluator than the hack itself.
- Directly relevant to RLVR pipelines, PRM training, and any superhuman-maths system where the only available verifier is the one being gamed. See [reward-hacking.md](reward-hacking.md).
- Gives a concrete method for auditing a swarm: if a result spreads unusually fast through the group, the D² Test tells you whether it's insight or contagion.

## Gotchas & tricks

- **Unrelated means unrelated.** If the diversification problems share structure with the target, a legitimate technique can transfer. The authors sample problems from disjoint domains.
- **Capability-matched weaker models.** $M_w$ must be strong enough to actually *apply* an imported technique if offered, but weak enough that it can't solve the diversification problems unaided. Picking $M_w$ is the main craft knob.
- **The floor $\tau$ is empirical.** Calibrate on known-good proofs (human-written, verified by multiple independent checkers) vs known hacks (synthetic exploits of the chosen verifier).
- **Composable with other audits.** Combine with CoT monitoring and ensemble verifiers; D² Test is an orthogonal signal.
- **Negative result is weak.** Non-transfer does not guarantee insight — a very problem-specific hack also won't transfer. The test flags the suspicious cases; it does not certify the rest.

## Sources

- Paper: *Proof or Hack? Hacks are Contagious, Intelligence is Less So* — Lin & Belkin, Amazon, 2026 — [arXiv:2612.15466](https://arxiv.org/abs/2612.15466).
- Related: *Reward Hacking in Reinforcement Learning* — Skalse et al., 2022 — formal substrate the D² Test diagnoses.
