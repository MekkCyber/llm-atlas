# Online RL for Few-Step Diffusion (Distribution-Matching)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** An online RL framework for few-step diffusion models that trains the generator against a **black-box reward** using **distribution matching over rollouts** — no pretrained teacher, no backprop through the sampler, no explicit likelihoods. Imports the GRPO/RLVR playbook from LLM post-training into the diffusion world. Scales to a 33B joint audio-video model and to Wan2.1 at 1.3B and 14B (DiffusionPOND, 2026).

**Prereqs:** [_rl.md](./_rl.md), [grpo.md](./grpo.md), [rlvr.md](./rlvr.md)
**Related:** [_rewards.md](./_rewards.md) · [rejection-sampling.md](./rejection-sampling.md) · [../multimodal/_unified-multimodal-models.md](../multimodal/_unified-multimodal-models.md)

---

## What it is

Reward-tuning diffusion models has been constrained by two choices that don't scale:
- **DDPO / DRaFT family** — backprop a reward gradient through the sampler. Requires a differentiable reward and a tractable sampler graph; memory cost grows with the number of diffusion steps.
- **Reward-weighted regression / RAFT** — generate, filter, and fine-tune. Simple but offline; distribution drift over iterations is hard to control.

**Online distribution-matching RL** sidesteps both. The reward is treated as a black box, and the generator is updated to match a *reward-weighted target distribution* over rollouts — the same move GRPO makes for LLMs. Few-step generators (1–4 sampling steps) make this practical, because a full rollout is short enough to batch at scale.

## How it works

Per batch:

1. Sample a group of $G$ generations from the current few-step generator $\pi_\theta$ per prompt.
2. Score each with the (black-box) reward $r$.
3. Compute a **group-normalized advantage** $A_i = (r_i - \bar r)/\text{std}(r)$ — GRPO baseline.
4. Update the generator with a **distribution-matching objective** over the rollouts:
   $$ \mathcal{L}_{\text{DM}} = -\mathbb{E}_i\big[ A_i \cdot \log \pi_\theta(\text{rollout}_i) \big] + \beta \cdot \text{KL}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big) $$
   with the KL to a reference generator for stability.

No teacher is required. No reward gradient is required. The only backprop is through the generator's own rollout log-density (tractable for few-step samplers, where the state space is low-dimensional).

## Why it matters

- **Scales to 33B joint audio-video models** — a setting where reward-gradient methods are infeasible because the sampler state is enormous.
- **Decouples reward from differentiability** — CLIP score, human-preference models, verifiers, classifiers all drop in without an adapter.
- **Imports the LLM RL toolkit** — group baselines, KL anchoring, warm-start from supervised, length / entropy regularizers. The entire RLVR / GRPO reasoning stack carries over.
- **Few-step is the regime** — the method relies on generators that need only 1–4 sampling steps for its tractability; perfectly aligned with modern distillation-based samplers.

## Gotchas & tricks

- **Few-step requirement is strict**: at 20+ sampling steps the rollout log-density becomes intractable and distribution-matching reduces to policy gradient on a sparse signal.
- **KL anchor to reference**: without a KL term the generator collapses to the maximum-reward mode (adversarial examples for the reward model).
- **Reward hacking is immediate**: with a learned reward model, the generator finds its failure modes in a few hundred steps. Mix in a diverse reward (e.g. preference + aesthetic + verifier) or refresh the reward model on new samples.
- **Prompt coverage**: narrow prompt distributions overfit the reward. Keep the training prompt pool as broad as the eval set.
- **Composes with distillation**: use a distilled few-step base as $\pi_{\text{ref}}$, then RL on top.

## Sources

- Paper: *DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step Diffusion Models* — 2026 — [arXiv:2612.03900](https://arxiv.org/abs/2612.03900).
- Related: DDPO (Black et al., 2023); DRaFT (Clark et al., 2024); diffusion-DPO.
