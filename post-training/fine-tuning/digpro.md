# DiGPro (Dominant-Direction Projection)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A prior-data-free continual-learning method for LoRA-tuned MLLMs. DiGPro keeps a short buffer of recent gradient directions, extracts their dominant subspace via SVD, and projects that subspace *out* of every new update. The key empirical finding: catastrophic forgetting is amplified when gradients concentrate on a few directions earlier tasks also used — remove that concentration and forgetting drops.

**Prereqs:** [README.md](README.md)
**Related:** [../../multimodal/README.md](../../multimodal/README.md)

---

## What it is

Continual instruction tuning on a multimodal LLM runs the risk that each new task's LoRA updates overwrite features earlier tasks relied on. Replay buffers (store prior-task data and mix it back in) are the usual fix, but at the price of storing and retraining on old data.

DiGPro looks at *gradient geometry* instead. When consecutive task gradients land in a shared low-rank subspace, every new update pulls on the same features — and those features are exactly the ones earlier tasks learned. The fix: remove the dominant direction from the current gradient *before* applying it. Nothing to store, no prior-task data needed.

---

## How it works

Maintain a sliding window buffer of the last B gradient directions seen during training (B small — tens to hundreds of steps).

At each update step:

1. Stack the buffer into a matrix $G \in \mathbb{R}^{B \times d}$ (d = parameter count, approximately — in practice per LoRA-block).
2. Compute the top-k left singular vectors $U_k$ of $G$ (small SVD; k = 1 is often enough).
3. For the current step's gradient $g$, project out the dominant subspace:
   $$g' = g - U_k U_k^\top g$$
4. Apply the modified gradient $g'$ via the optimizer.

Because the buffer slides, the projected-out directions adapt to the current trajectory — it's not a frozen null-space constraint like earlier orthogonal-gradient methods.

---

## Why it matters

- **No prior-task replay.** Compatible with privacy-restricted settings where old data can't be retained.
- **LoRA-native.** The small per-block SVD is cheap because LoRA-block parameter counts are small.
- **Diagnostic value.** Gradient-concentration (measured as the energy fraction captured by the top singular vector) *predicts* how hard forgetting will hit, independent of the fix. That alone is useful for continual-tuning pipelines.

Across cross-modal and vision-centric continual-learning benchmarks, DiGPro reduces forgetting relative to standard LoRA sequential tuning and to data-free regularization baselines.

## Gotchas & tricks

- **Buffer window size.** Too short and the dominant direction is noisy; too long and it over-constrains new tasks. Tune per setup.
- **k > 1.** For heavy-tailed gradient spectra, projecting out k = 1 misses useful directions. In practice k = 1 to 3; measure the top-k energy fraction.
- **Interaction with weight decay.** Weight decay also moves weights but outside the projection; verify they don't fight.
- **Per-block vs. flat SVD.** Flattening across all LoRA blocks pools information but blurs module specialization; per-block SVD is safer for mixed-modality setups.

## Sources

- Paper: *Concentrated Gradients Amplify Forgetting: Dominant-direction Projection for Continual Multimodal Learning* — Zhang, Han, Dai, Liu, Chu, Koniusz, 2026 — [arXiv:2612.32044](https://arxiv.org/abs/2612.32044).
