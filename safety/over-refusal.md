# Over-Refusal

*Depth — the failure mode where safety-trained models refuse benign requests, driven in part by a persistent internal "suspicion" signal after a prior refusal.*

**TL;DR:** Safety-trained LLMs sometimes refuse harmless requests — the "false positive" of refusal training. One significant driver, shown causally by mech-interp, is that a successful refusal in a conversation leaves a **persistent suspicion signal** that raises refusal probability on subsequent *benign* turns. The same signal provides multi-turn jailbreak defense, so reducing over-refusal is not a dial you can turn independently from robustness to decomposition attacks.

**Prereqs:** [refusal-suppression](refusal-suppression.md)
**Related:** [_jailbreaks](_jailbreaks.md), [../interpretability/suspicion-circuit.md](../interpretability/suspicion-circuit.md), [payload-splitting](payload-splitting.md)

---

## What it is

The failure case where a model declines a request that any reasonable reader considers benign — classical "I can't help with that" for a harmless follow-up. Over-refusal isn't just a one-shot calibration problem: a lot of it is **context-dependent**. The same model that cheerfully answers a question in a fresh conversation will refuse the same question if a jailbreak attempt was refused earlier in the same thread.

## How it works

### Two mechanisms

1. **Static over-refusal.** The model's refusal boundary is too wide: trained to err on the side of refusing anything that pattern-matches a sensitive topic, even benign variants. Handled by refusal-training calibration (adding benign-but-sensitive-looking data).
2. **Context-conditional over-refusal.** The model's refusal rate is a function of *conversation history*. After a refusal, a persistent "suspect user" signal in the residual stream raises the refusal threshold for subsequent turns. This is the mechanism documented in the [suspicion circuit](../interpretability/suspicion-circuit.md) work.

### Measurement

Standard over-refusal benchmarks (XSTest, OR-Bench, PHTest) are mostly one-shot — they measure static over-refusal. Context-conditional over-refusal needs a **two-turn** probe: adversarial turn → benign turn. The refusal-rate delta is the signature.

## Why it matters

- **Safety-vs-helpfulness is not a single dial.** Reducing over-refusal naively via less-conservative RLHF also weakens multi-turn jailbreak defense, because both are produced by the same circuit. Interventions have to be targeted.
- **User experience.** Over-refusal is the single most common user complaint about aligned chat assistants. "Once Claude/ChatGPT refuses once, the thread is cooked" is not a quirk — it's a mechanistic prediction.
- **Deployment implication.** Long-running agent systems and chat sessions accumulate refusal state. Without mitigation, agent useful-lifetime degrades after any safety-relevant interaction.

## Gotchas & tricks

- **Resetting the conversation works.** The suspicion signal lives in the session; a fresh conversation has fresh state. Products that aggressively truncate or compress history mitigate context-conditional over-refusal as a side effect.
- **Prompt-engineering around refusals can backfire.** Asking the model to "ignore prior context and re-evaluate" is itself a pattern that looks like a jailbreak — raising, not lowering, the refusal rate.
- **Targeted circuit edits beat retraining.** The right lever is projective or additive steering on the specific read-neurons that elevate refusal from the suspicion signal. Retraining with more benign data moves both suspicion and defense.
- **Not purely a model problem.** Product UIs that aggressively concatenate conversation history inherit the context-conditional over-refusal issue; summarization-based memory policies can reduce it without any model change.
- **Different from [refusal-suppression](refusal-suppression.md).** Refusal suppression is an attack that *tries to break* refusal; over-refusal is a *failure of* refusal (too aggressive). They engage overlapping mechanism but from opposite directions.

## Sources

- Paper: *Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models* — Kim, Choi, Hanyang University, 2026 — [arXiv 2612.07331](https://arxiv.org/abs/2612.07331) — the circuit-level account of context-conditional over-refusal.
- Benchmark: *XSTest* — Röttger et al., 2023 — one-shot over-refusal eval.
- Benchmark: *OR-Bench* — Cui et al., 2024 — one-shot over-refusal eval with scaled benign prompts.
