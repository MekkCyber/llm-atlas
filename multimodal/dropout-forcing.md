# Dropout Forcing
*Depth — an unbiased history-regularization trick for autoregressive long-video generation: drop random past-frame tokens during training so the model learns to tolerate partial-history contexts without biasing the rollout distribution.*

**TL;DR:** **Dropout Forcing** (Alibaba, 2027) attacks the drift that makes minute-scale autoregressive video generators degrade. Teacher-forcing conditions only on ground-truth history (no exposure to imperfect conditioning), while full rollout is expensive and introduces bias. Dropout Forcing drops a **random subset of past-frame tokens** each training step, giving the model experience of partial-history contexts while keeping the training distribution an unbiased estimator of the deployed rollout distribution.

**Prereqs:** [pre-training/_training-stability.md](../pre-training/_training-stability.md)
**Related:** [README.md](./README.md)

---

## What it is

A training-time regularizer sitting between exposure-bias fixes (teacher forcing) and exposure-bias awareness (scheduled sampling, rollout fine-tuning). The "dropout" is over history tokens, not weights; "forcing" refers to training the model in conditions matching deployment.

## How it works

At each training step, for each history-frame token:
- Drop with probability `p` (a schedule over training).
- Keep otherwise.

The model then predicts the next frame from the sparsified history. Because dropped tokens are replaced by learnable mask / placeholder tokens rather than generated continuations, the training distribution does not shift toward any particular rollout trajectory — it samples an **unbiased** slice of the "some-history-missing" distribution.

At inference, the model sees the actual (possibly noisy) history it rolled out itself; exposure to partial-history contexts during training means drift no longer causes catastrophic degradation later in the rollout.

## Why it matters

Long-horizon video is bottlenecked by train/test mismatch, not just parameter count. Dropout Forcing is a cheap, no-extra-parameter fix that improves minute-scale rollout without the cost of full rollout training or the bias of scheduled sampling. Applies to any autoregressive multimodal decoder with a long history — world models, VLAs, long-form audio generation.

## Gotchas & tricks

- Drop schedule matters: too low and the regularization is weak; too high and the model over-relies on "short-history" inference.
- Watch interaction with positional encodings — dropped tokens still occupy positions, which the model must learn to handle cleanly.
- Not the same as masked-token pretraining: the target is the next frame, not the dropped ones.

## Sources

- Unbiased Historical Regularization for Minute-Scale Video Generation — Zhang, Wang, Shu, et al. (Alibaba), 2027 — [arXiv:2612.49296](https://arxiv.org/abs/2612.49296)
