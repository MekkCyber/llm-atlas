# Latent-Chain SVD Decomposition
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Latent chain-of-thought models that are trained only on outcome rewards collapse their intermediate latent states toward a single "ideal exit" direction. Applying compact SVD to the stacked latent-reasoning matrix splits it into a *principal direction* (the logical form) and an *orthogonal subspace* (strategy shifts, self-correction). An auxiliary loss that aligns principal directions and spreads chains across the orthogonal subspace restores accuracy on harder problems.

**Prereqs:** [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md), [../post-training/reasoning/orm.md](../post-training/reasoning/orm.md)
**Related:** [../post-training/reasoning/prm.md](../post-training/reasoning/prm.md)

---

## What it is

Latent CoT replaces natural-language reasoning steps with a short, fixed-length sequence of continuous latent vectors $z_1, \ldots, z_T$ that the model unrolls internally before emitting an answer. Training is usually driven by outcome rewards only — the chain is "correct" if the answer is correct. This creates a measurable pathology: successful chains converge toward one direction in latent space, and that collapse hurts the model on hard problems where multiple reasoning strategies are needed.

The paper offers a geometric decomposition that makes the collapse measurable and provides a loss to prevent it.

## How it works

Stack the chain into a matrix $Z \in \mathbb{R}^{T\times d}$ and apply compact SVD: $Z = U\Sigma V^\top$.

- **Principal direction** $v_1$: the first right-singular vector, interpreted as the *logical form* of the chain — the dominant reasoning direction.
- **Orthogonal subspace** $V_{\perp} = [v_2, \ldots, v_r]$: the space of *semantic transitions* — strategy shifts, backtracking, self-correction.

Outcome-only training causes $z_t$ for successful chains to concentrate along $v_1$ and collapse $V_\perp$. The paper's auxiliary loss has two terms:

$$
\mathcal{L}_{\mathrm{aux}} = \underbrace{\|v_1^{\mathrm{student}} - v_1^{\mathrm{teacher}}\|}_{\text{logical-form alignment}} \;+\; \lambda \underbrace{\mathrm{Disp}(Z^{\mathrm{student}} V_\perp^{\mathrm{student}})}_{\text{dispersion in orthogonal subspace}}.
$$

Dispersion is a scalar measure of how spread the projected chain is in $V_\perp$; higher dispersion means the chain actually moves between strategies rather than hugging the principal direction. The teacher is a stronger model's chain for the same problem.

## Why it matters

- **Diagnoses a specific failure mode of latent-CoT RL** (collapse under outcome rewards) rather than reporting it as a generic accuracy gap.
- **Delivers a concrete loss that beats outcome-only baselines** by 12.7–35.5% average relative Pass@1 on harder math-reasoning settings across Llama 3 and Qwen 3.
- **Bridges interpretability and post-training.** A measurable latent-space property (collapse of $V_\perp$) becomes a training signal, a pattern worth exporting to other latent-reasoning schemes.

## Gotchas & tricks

- **Choice of rank $r$.** Too high and the dispersion term rewards noise; too low and strategy shifts get lumped into the principal direction. Empirically small $r$ (3–8) works.
- **Teacher dependence.** Alignment needs a teacher's principal direction; absent one, the loss reduces to pure dispersion and gains shrink.
- **Dispersion metric.** Variance-based is simplest; log-determinant is more robust to outlier steps. The paper uses a specific variance measure (see §3).
- **Does not apply to token-level CoT.** The decomposition is defined for continuous latent chains; discrete token chains need a different handle.

## Sources

- Paper: *Geometric Decomposition of Reasoning Logic in Latent Spaces* (2026) — [arXiv:2612.28819](https://arxiv.org/abs/2612.28819).
