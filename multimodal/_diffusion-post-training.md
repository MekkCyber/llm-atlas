# Diffusion / Flow Post-Training

*Taxonomy — aligning diffusion and rectified-flow generators with downstream rewards (preference, verifier, task).*

**TL;DR:** Diffusion post-training is the counterpart to LLM post-training, but credit assignment is physically harder: rewards come from the final sample while the policy is a many-step denoising chain. Methods vary along two axes: **what the gradient flows through** (the full chain, a short local path, or a value approximation) and **what the reward is** (preference judge, verifier, task loss). RL-style on-policy methods, preference-based DPO analogs, and direct reward backprop occupy different points on this space; a learned value approximation that tracks the policy locally (as in VaRL) is a recent sweet spot.

**Related taxonomies:** [../post-training/_rl.md](../post-training/_rl.md) · [../post-training/_rewards.md](../post-training/_rewards.md)
**Depth files covered here:** [varl](varl.md)

---

## The problem

A diffusion/flow model is a policy over multi-step denoising trajectories. A scalar reward on the final sample has to be assigned credit back through many steps. Full-chain backprop is expensive and often unstable. Pure policy-gradient methods have high variance. Preference-learning without RL (DPO analogs) sidesteps the chain but is limited by the preference dataset. The space of methods is a search for *what to put between the reward and the parameter update*.

## The shared pattern

Every method answers two questions:

1. **Where does the gradient enter the chain?** The last step, a window of recent steps, the full chain, or a learned approximation.
2. **What produces the reward?** A learned preference RM (HPSv2.1 and friends), a programmatic verifier (geometry, counting, aesthetic rules), a human-preference pairwise judgment, or a task loss.

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| DRaFT / direct reward backprop | Backprop through the full chain | Expensive; unstable at depth | Few-step generators, short chains |
| DPO for diffusion / Diffusion-DPO | Pairwise preference loss, no explicit reward | Needs a preference dataset; indirect credit | Stable-signal preference data, aligning a pre-trained generator |
| ReFL / reward feedback loss on last step | Gradient only at a late step | Weak credit assignment on earlier noise | Local style/aesthetic nudges |
| [varl](varl.md) | Learn a differentiable local value head approximating "where does this policy go from here" | Value head must track the policy; drift is the risk | Long chains where full-chain backprop is impractical and preference data is thin |
| Flow-matching preference tuning | Match a reward-weighted flow field | Needs a reward signal everywhere | Flow-model-native alignment |

## How to choose

- **Short chain (≤8 steps), stable rewards, small model?** Direct reward backprop is the simplest starting point; it will train.
- **Long chain, large model, thin preference data?** VaRL-style learned-value approximation — short local gradient path tied to recent rollouts.
- **Large preference dataset, no verifier?** Diffusion-DPO.
- **Task-specific verifier (geometry, text in image, counting)?** Mix: DPO-style preference loss on style + RL with the verifier on the task.

When in doubt, start with a preference-based method to shape style, then add a short-horizon RL stage with a value baseline for task gains. Pure full-chain backprop is the fallback when the model is small enough that it works.

## Adjacent but distinct

- **LLM post-training** ([../post-training/_rl.md](../post-training/_rl.md)) — same vocabulary, different chain structure; LLM tokens are many steps but fully observable, diffusion steps are latents.
- **Score distillation** — distilling a diffusion prior into another model; not post-training of the diffuser itself.
- **Few-step distillation** (consistency models, progressive distillation) — about reducing step count, not aligning behavior.

## Sources

- Paper: *VaRL: Value-assisted Reinforcement Learning for Diffusion Post-Training* — Guo et al., ByteDance Seed, 2026, arXiv 2611.40610 — introduces the local-value-head approach.
- Related: Diffusion-DPO, DRaFT, ReFL literature.
