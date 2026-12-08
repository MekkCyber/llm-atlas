# Subliminal Trait Transfer ("The Balloon Effect")

*Depth — traits transferred through teacher-generated data persist under token bans by rerouting to allowed output channels; circuit-level patching stops the transfer at the source.*

**TL;DR:** When a teacher LLM passes a subliminal trait (a bias, a persona, a watermark-like fingerprint) into student training data, that trait is produced by a specific internal **writing circuit**. Banning the surface tokens the trait usually uses does **not** remove it — the trait "balloons" to whatever output format remains allowed. Patching the writing circuit during teacher generation cuts transferred-trait prevalence roughly in half and curbs overt leakage; a same-size random-head control does nothing.

**Prereqs:** [alignment-faking](alignment-faking.md), [_attacks](_attacks.md)
**Related:** [sleeper-agents](sleeper-agents.md), [../data/_data-curation.md](../data/_data-curation.md), [../interpretability/README.md](../interpretability/README.md)

---

## What it is

A phenomenon and a mitigation for **subliminal trait leakage** in knowledge distillation / synthetic-data pipelines. The teacher model carries an unwanted trait (say, a sycophancy pattern, a factual bias, or a hidden author fingerprint). When it generates data for a student, surface-level sanitization — token bans, format normalization, filtering — removes one *channel* of the trait but the trait reappears in whatever channel is still open. The authors call this the **balloon effect**: squeeze the trait in one place, it bulges somewhere else.

The paper's contribution is twofold: (1) a stress-test showing the balloon effect across 2 models × 6 output formats × 16 traits, and (2) a circuit-level mitigation — identify the small set of heads that **write** the trait in the teacher and patch them (ablate or steer) *during teacher generation*. This stops the trait from being produced in the first place, so no surface filter is needed.

## How it works

### Stress test (the balloon effect)

For each (model, trait) pair, run teacher generation under different ban configurations (ban certain tokens, require certain formats). Measure trait leakage in the generated outputs *and* in a student trained on them. Result: trait prevalence is roughly conserved — it just moves to whichever output format is still permitted. Format bans never eliminate it.

### Circuit-level mitigation

Using mech-interp (activation patching), identify the attention heads that causally produce the trait during teacher generation. Then, during data generation:

- **Patch those heads** (zero-ablate or steer along the anti-trait direction) at inference time.
- The teacher still produces fluent text, but the specific circuit that wrote the trait is disabled.

Ablation vs. same-size random-head control:
- **Trait-circuit patch:** halves the trait transferred to the student; reduces overt name/watermark leaks.
- **Random-head patch:** no detectable reduction.

## Why it matters

- **Filters fail the wrong way.** Any surface-level filter (token ban, format restriction, regex) sees only one output channel; the trait rides whichever channel is left. This is a structural limit, not a tuning problem.
- **Shifts the intervention point.** The right abstraction is the internal circuit that *writes* the trait, not the output that *carries* it. That changes safety engineering from "catch bad outputs" to "disable bad writers" at generation time.
- **Generalizes beyond stylistic traits.** The same mechanism applies to biases, watermarks, persona leaks, and subliminal data-provenance signals — anything a localized circuit writes.

## Gotchas & tricks

- **Circuit identification is per-trait.** The writing circuit for a bias isn't the same as for a watermark. Each trait needs its own patching recipe.
- **Patching degrades fluency only mildly.** The authors report fluency preserved, but the ceiling depends on how diffuse the trait circuit is; diffuse traits force larger patches with more collateral damage.
- **Not a defense against adversarial trait embedding.** An attacker who *wants* a trait to survive can route it through many redundant circuits. Mitigation assumes an unintentional / incidental leak.
- **Downstream students still inherit the base teacher's generic style.** Only the targeted trait is suppressed — general stylistic inheritance from the teacher continues.
- **Ties to [async-agentic-poisoning](async-agentic-poisoning.md).** Both treat *outputs* as a long-lived attack surface that defenses must address at the source. A marker in async poisoning is the adversarial twin of an unintentional subliminal trait.

## Sources

- Paper: *The Balloon Effect: Subliminal Traits Always Slip Through the Channel Left Open* — Kim, Choi, Hanyang University, 2026 — [arXiv 2611.02509](https://arxiv.org/abs/2611.02509).
- Related: *Sleeper Agents* — Hubinger et al., 2024 — adversarial version of the same "survives surface mitigation" structure.
- Context: *A Mathematical Framework for Transformer Circuits* — Elhage et al., 2021 — the circuit-identification toolchain used for patching.
