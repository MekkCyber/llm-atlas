# RankGPO
*Depth — GRPO-style group-relative post-training for deterministic flow-matching models, via a listwise ranking loss.*

**TL;DR:** [GRPO](grpo.md) is the default group-relative RL algorithm for LLMs, but it depends on a stochastic sampler. Flow-matching models use **deterministic ODE** samplers, and converting them to stochastic SDEs — the usual fix — converges slowly. **RankGPO** keeps the deterministic sampler and replaces GRPO's z-score advantage with a **listwise cross-entropy** over samples drawn from the same prompt: samples the reward model prefers are trained to have lower flow-matching velocity-prediction error. Introduced for video flow models (2026); reports faster training than SDE-based GRPO baselines and better in- and out-of-distribution video metrics.

**Prereqs:** [grpo](grpo.md), [_rl](_rl.md), [dpo](dpo.md)
**Related:** [_rewards](_rewards.md), [reasoning/long-cot-rl](reasoning/long-cot-rl.md), [../multimodal/README](../multimodal/README.md)

---

## What it is

A post-training objective for flow-matching generative models (image, video, audio). Setting:

- **Policy** is a flow-matching model, parameterized by a velocity field; sampling is deterministic given a noise seed.
- **Reward** is an external reward model that scores samples (video quality, prompt alignment, aesthetic).
- **Goal** is to shift the policy toward higher-reward samples while keeping the deterministic ODE sampler.

## How it works

### The problem with GRPO on deterministic samplers

GRPO's z-score advantages assume stochastic rollouts: the sample is drawn from $\pi_\theta$ and the policy-gradient ratio $\pi_\theta/\pi_{\theta_{\text{old}}}$ is well defined. A deterministic ODE sampler has no next-token stochasticity for the policy gradient to act on. The standard workaround is converting the ODE sampling into an equivalent SDE (adding noise to the dynamics) so that samples become stochastic; the GRPO objective applies, but convergence slows because the added noise raises variance.

### The RankGPO objective

For each prompt $q$, sample $G$ outputs from the current model and score them with the reward model $r_1, \ldots, r_G$. Convert the scores to a target preference distribution over the group (softmax over rewards). RankGPO trains the model so that the per-sample **flow-matching loss** $L_{\text{FM}}(o_i)$ is small for high-reward samples and large for low-reward samples, under a listwise cross-entropy:

$$
L_{\text{RankGPO}} = -\sum_{i=1}^{G} p_i \cdot \log \frac{\exp(-L_{\text{FM}}(o_i))}{\sum_j \exp(-L_{\text{FM}}(o_j))}
$$

with $p_i = \mathrm{softmax}(r_i / \tau)$ the preference target. The deterministic ODE sampler is kept at both training and inference; no SDE conversion.

### Pattern-level similarity to DPO and GRPO

RankGPO shares DPO's listwise framing (preferences over multiple samples) but trains a flow-matching loss rather than a classification log-ratio, and keeps the group-relative baseline implicit in the softmax target (same rationale as GRPO's z-score, different mechanics).

## Why it matters

- **Opens GRPO-style post-training to deterministic generative models.** Video and image flow matching are current state-of-the-art for generative; the SDE-conversion cost had been a blocker for applying GRPO-style reward alignment at reasonable scale.
- **Keeps the fast sampler.** Deterministic ODE samplers are cheaper per step and more predictable; preserving them during RL is a real production win.
- **A clean listwise objective.** Listwise ranking fits naturally with reward models that produce comparable scalars across group members; it generalizes DPO's pairwise form.

## Gotchas & tricks

- **Temperature $\tau$ in the preference softmax matters.** Too low → one sample dominates and the training signal is nearly pointwise; too high → the preferences wash out. Tune with the reward distribution's scale.
- **Group size trades variance and cost.** As with GRPO, small $G$ (4–8) is cheap and noisy; large $G$ (32+) is slow. Video flow models' sampling cost makes small $G$ especially tempting but amplifies ranking noise.
- **Needs a stable reference model for regularization.** RankGPO can be combined with a KL penalty to a reference flow model (same role as GRPO's $\beta \cdot \mathrm{KL}$) to prevent reward hacking — the paper trains without an explicit text-space KL but the deterministic sampler plus a strong reward model is doing some of that stabilizing work.
- **OOD transfer is informative.** If your gains disappear on OOD prompts, your reward model or data distribution is narrower than you think; the paper tests in and out of distribution for exactly this reason.
- **Not a free generalization to text LLMs.** For LLMs, GRPO on stochastic sampling is cheap and standard; RankGPO's win is specific to the deterministic-sampler regime.

## Sources

- Paper: *RankGPO: Efficient Reward Alignment for Video Flow Models via Listwise Ranking* — anon., 2026 — [arXiv:2612.29448](https://arxiv.org/abs/2612.29448). Introduces the listwise cross-entropy objective and reports faster training than SDE-based GRPO baselines on video benchmarks.
- Related: [grpo](grpo.md), [dpo](dpo.md) — the two closest existing group-based RL objectives.
