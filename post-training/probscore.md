# ProbScore
*Depth — a zero-shot, non-hackable reward for RL post-training of generative models, built from a compact VLM's token probabilities.*

**TL;DR:** ProbScore scores a generated image (or video, or other output) by asking a small frozen multimodal LLM, in zero shot, how probable the correct answer is given the prompt and the image. Because the scoring model is never trained to agree with human preferences on *generated* images, the policy can't easily game it the way it games preference-RMs. Introduced in Imago (compositional text-to-image RL).

**Prereqs:** [_rewards](_rewards.md), [_rl](_rl.md)
**Related:** [rejection-sampling](rejection-sampling.md)

---

## What it is

A reward function for RL fine-tuning of text-to-image (or text-to-video) models. Given a prompt $q$, a generated image $x$, and a frozen compact VLM $V$:

$$
R(q, x) = \sum_{c \in \text{questions}} w_c \cdot V(c_\text{correct} \mid q, x)
$$

where each question $c$ is a compositional check ("Is there a red cube?", "Is the cat to the left of the dog?") and $V(c_\text{correct} \mid \cdot)$ is the VLM's zero-shot log-probability of the correct answer token. The weights $w_c$ are typically uniform.

Unlike a preference reward model trained on human labels of generated images, $V$ is never fine-tuned on this distribution — it is a generic VLM used in zero shot.

## How it works

RL loop (as in Imago):

1. Policy generates $N$ candidate images for a prompt.
2. For each image, run $V$ zero-shot on each compositional question and extract the probability on the correct-answer token.
3. Aggregate (weighted sum or product) into the per-image reward.
4. Use GRPO/DPO/etc. to update the generator toward higher-ProbScore candidates.

Two engineering details that matter:

- **Length-stratified evaluation.** Compositional difficulty scales with prompt length. Keep a stratified eval split and re-weight the training distribution accordingly.
- **Short-to-long curriculum.** Start RL on short compositional prompts; progressively shift to longer ones. Stabilizes training and beats single-stage.

## Why it matters

Learned preference-reward models for T2I are **systematically hacked** during online RL — the policy finds high-score outputs that humans would reject. ProbScore replaces the learned RM with an off-the-shelf VLM used zero-shot, which has three consequences:

- **Cheaper.** No preference-RM to train or maintain.
- **Harder to hack.** The scoring VLM wasn't trained on generated images for this task, so adversarial examples transfer less.
- **Compositional by construction.** The reward decomposes over explicit questions, so you can read off *which* compositional check failed and curriculum-design against it.

Imago reports open-source SOTA at 6B/8B using ProbScore where every preference-RM baseline got hacked.

## Gotchas & tricks

- **VLM size.** A compact VLM (1B–3B) works and is cheap; frontier VLMs are overkill and expensive per rollout.
- **Question bank quality.** ProbScore is only as good as the questions in the bank. Auto-generated questions from prompts work but need a sanity filter.
- **Still hackable at the margin.** Any scoring function is hackable given enough optimization pressure — ProbScore is harder to hack than preference RMs, not unhackable.
- **Not a free replacement for human preferences.** For aesthetic/style alignment ("make it more cinematic"), ProbScore gives no signal. Compose with a preference RM for those axes if needed.
- **Numerical stability.** Scoring via a probability on one token can saturate; use log-probabilities and a temperature to stay informative.

## Sources

- Paper: *Imago: Unlocking Compositional Visual Generation via Reinforcement Learning* — Li et al., SHI Labs, 2026 — arXiv:2612.16496.
- Related: VQAScore, TIFA — earlier VLM-as-scorer reward designs for T2I.
