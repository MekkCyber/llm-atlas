# Flow Representation Distribution Matching (FlowRDM)
*Depth — post-training flow/diffusion models by matching samples to a reward-weighted distribution in feature space, without reward gradients.*

**TL;DR:** FlowRDM fine-tunes a flow-matching generator by making its sample distribution match a *reward-weighted target distribution*, measured in the feature space of a frozen encoder. Unlike policy-gradient post-training it never needs reward gradients, and unlike SFT it never needs supervised samples — just a scalar reward you can query. Transfers across text-to-image, video, world models, driving simulators, and robot control with one recipe.

**Prereqs:** [_rl](_rl.md), [_rewards](_rewards.md)
**Related:** [probscore](probscore.md)

---

## What it is

A post-training objective for continuous generative models (flow matching, diffusion). Given a pretrained generator $p_\theta$ and a (possibly black-box) scalar reward $r$, define the reward-weighted target

$$
q^*(x) \propto p_\theta(x) \cdot \exp(\beta \cdot r(x))
$$

and fine-tune $p_\theta$ to match $q^*$ *in the feature space of a frozen encoder* $\phi$ — i.e., match the distributions of $\phi(x_\theta)$ and $\phi(x) \sim q^*$. The feature-space match is crucial: distribution matching in pixel/raw space is intractable for high-dimensional outputs.

Because the objective is distributional, $r$ is used only to **reweight samples**, never to backprop through — $r$ can be any black-box scoring function (human eval, environment success, learned RM).

## How it works

Per-batch update:

1. Sample $N$ candidate outputs from the current model.
2. Score them: $w_i \propto \exp(\beta r(x_i))$.
3. Push features $\phi(x_i)$ through a kernel (MMD, feature-space Wasserstein, or a learned critic) against a buffered target set of top-weighted samples.
4. Flow-model parameters update to reduce the feature-space discrepancy.
5. Periodically update the target buffer with new high-reward samples.

The frozen encoder $\phi$ can be CLIP, DINOv2, a video embedding, or any other pretrained feature extractor appropriate for the modality.

## Why it matters

Current flow/diffusion post-training splits into two camps:

- **Policy-gradient / RL** — needs REINFORCE-style variance control or a differentiable reward. Expensive and brittle.
- **SFT / reward-weighted regression** — needs supervised targets; doesn't scale without samples.

FlowRDM offers a third path with practical advantages:

- Black-box rewards work. You never need $\nabla r$.
- One recipe transfers across modalities: T2I, video, world-models, driving, robot control.
- Stable training because the objective is distributional, not high-variance reward-scaled gradients.

For settings like simulators and robot control where rewards come from environment evaluation (not a differentiable model), this is often the only option.

## Gotchas & tricks

- **Encoder choice dominates behavior.** Features that don't capture the axis you care about mean the match is blind to that axis. Audit by looking at which samples the current model is matched to vs. those it's pulled away from.
- **Buffer freshness.** A stale target buffer anchors the model to old high-reward samples and blocks further improvement. Refresh at a fixed cadence.
- **$\beta$ tuning.** Low $\beta$ ≈ SFT on everything; high $\beta$ ≈ concentrate on the top sample. A moderate $\beta$ matched to the reward's dynamic range works best.
- **Mode collapse.** Aggressive distribution matching can collapse to the top-reward sample's region. A diversity penalty (feature-entropy term) helps.
- **Multi-modal rewards.** If the reward decomposes into independent axes (compositionality + aesthetics), match in a *product* of feature spaces or train one encoder per axis.

## Sources

- Paper: *Flow Model Post-Training as Representation Distribution Matching* — Karkus et al., NVIDIA / EPFL / Stanford, 2026 — arXiv:2612.16508.
- Prior art: MMD-based GAN training, SMILE, reward-weighted regression.
