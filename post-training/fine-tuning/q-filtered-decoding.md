# Q-Filtered Decoding (QFD)

*Depth — decode-time filtering that raises success rates while preserving responses the base model already got right, via a learned Q-head on the final hidden state.*

**TL;DR:** Tuning an LLM for safety, factuality, or reasoning usually breaks completions that were already good. QFD avoids this: at each decoding step, a **learned Q-head** on the base model's final hidden state estimates each candidate token's probability of leading to a successful completion, and tokens below a threshold are masked. Adds <0.25% parameters, leaves base weights frozen, runs at 99.7% of base throughput, and across 9 task-model pairs leaves 17–41% of the base model's successful generations unchanged while raising success rates by 0.02–0.21.

**Prereqs:** [../fine-tuning/README.md](README.md), [../_post-training.md](../_post-training.md)
**Related:** [../dpo.md](../dpo.md), [../../safety/refusal-suppression.md](../../safety/refusal-suppression.md)

---

## What it is

Fine-tuning for a narrow criterion — "don't refuse incorrectly," "stay faithful to the context," "solve math" — typically changes behavior on completions where the base model was already correct. The side effects can be worse than the original failure: a safety-tuned model refusing benign prompts, a faithfulness-tuned model paraphrasing less fluently, a math-tuned model regressing on code.

QFD gets the gain without the regression. The base model stays frozen. At decode, a small **Q-head** (one matrix on the last hidden state) estimates per-token success probability; tokens below a threshold are removed from the candidate pool, and standard sampling continues over what remains. Because the base weights don't move, completions that were already successful tend to pass unchanged — the Q-head rarely filters them.

## How it works

### Training the Q-head

Collect prompts labeled with a success function $s(q, o) \in \{0, 1\}$ (correct/incorrect for math, faithful/unfaithful for RAG, safe-compliance for safety). For each training trajectory, compute per-token success-to-go via a backup step (Bellman-style); supervised-train a linear head $Q(h_t) \approx P(\text{eventual success} \mid h_t)$ on the frozen base's final hidden state $h_t$.

Head size: a single $d_\text{model} \times |V|$ matrix (or $d_\text{model} \times k$ with a small projection for efficiency). The paper reports <0.25% extra parameters.

### Decoding

At each step:

1. Base model emits logits $\ell_t$ over vocabulary.
2. Q-head emits $Q_t \in \mathbb{R}^{|V|}$ on the same hidden state.
3. **Mask:** zero out probabilities for tokens with $Q_t < \tau$ (threshold).
4. Renormalize and sample from the filtered distribution.

Threshold $\tau$ is the one tunable; sweep it on a validation set. Higher $\tau$ = stronger filtering, higher success rate, more generations changed.

## Why it matters

- **Preserves what the base got right.** 17–41% of base-model successful generations are left unchanged; comparable-strength baselines (SFT, DPO at matched gain) leave <4%. This is the main selling point.
- **Parameter-free in practice.** <0.25% new weights, base frozen. Compatible with any downstream serving stack.
- **Decode-time intervention.** No retraining of the base; swap Q-heads per target criterion. One base + many Q-heads is a cheap deployment pattern.
- **Composable.** Multiple Q-heads can be AND'd (all must pass) for stacked criteria; this is simpler than multi-criterion fine-tuning.
- **Negligible throughput cost.** 99.7% of base throughput, median.

## Gotchas & tricks

- **Q-head is only as good as the success function.** Noisy labels → noisy filter → degraded quality. For subjective criteria (helpfulness, style) the labels need care.
- **Threshold $\tau$ trades success rate against preservation.** No free lunch — higher $\tau$ changes more generations; the paper reports the Pareto curves.
- **Can't do what SFT can.** QFD only *removes* tokens; it can't introduce behavior the base never produces. For fundamentally new capabilities, fine-tune or train the base.
- **Backup target choice matters.** Monte Carlo success-to-go is simpler but noisier; full Bellman backup with a value regressor is more sample-efficient but needs more infrastructure.
- **Watch for empty filter.** If $\tau$ is too high, all tokens get filtered and the model stalls. Add a fallback (e.g., lowest-$\tau$-passing token) or clamp $\tau$ per step.

## Sources

- Paper: *Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths* — Einbinder, Gal, Romano, Teh, Rebeschini (Oxford / Technion) — 2026 — [arXiv:2612.11172](https://arxiv.org/abs/2612.11172).
