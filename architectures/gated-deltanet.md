# Gated DeltaNet (GDN / Stable GDN-2)

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A linear-attention variant whose recurrent update implements a **delta rule** — "write new content, erase the overlapping old content" — gated by data-dependent forget terms. Gated DeltaNet (GDN) and its successor GDN-2 showed the strongest quality among linear-attention models at the 1–7B scale, but suffered from unpredictable training collapses at long context. **Stable GDN-2** (2026) traces the collapses to an *asymmetric erasure operator* whose non-normal transients amplify the recurrent state spectrally even without new writes, and fixes them by symmetrizing erasure and decay-gating residual writes — with a provable $O(\sqrt{T})$ state-norm bound.

**Prereqs:** [_linear-attention](_linear-attention.md), [multi-head-attention](multi-head-attention.md), [attention](../fundamentals/attention.md)
**Related:** [mla](mla.md), [../pre-training/_training-stability.md](../pre-training/_training-stability.md)

---

## What it is

A gated linear-attention family where each step both writes new $(k_t, v_t)$ into the recurrent state and *subtracts* the state's prediction for $k_t$ before writing. Formally, the update is:

$$
S_t = (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top
$$

The matrix $(I - \beta_t k_t k_t^\top)$ is the **erase operator**: it removes the component of $S_{t-1}$ aligned with $k_t$ before writing the new value, so the state's "answer" for key $k_t$ becomes $v_t$ (hence "delta rule"). $\beta_t$ is a learned gate.

## How it works

### The delta-rule structure

Compared with additive linear attention ($S_t = S_{t-1} + k_t v_t^\top$), the delta rule has **bounded state** in principle — repeated writes to similar keys overwrite rather than accumulate. This is why GDN-2 has stronger retrieval than RetNet / Mamba-2 at similar parameter counts.

### The instability

Stable GDN-2's diagnosis: the erase operator $(I - \beta_t k_t k_t^\top)$ is **symmetric** in isolation, but the *full* update $S_t = E_t S_{t-1} + W_t$ compounds a sequence of erase operators that act on the *rows* of $S$ while writes act on the columns — the composition becomes an **asymmetric (non-normal) operator**. Non-normal operators have a known pathology from control theory: their spectral radius can be $< 1$ while their transient growth (pseudospectral abscissa) is arbitrarily large. The recurrent state can blow up for many steps even though it eventually contracts — long enough to cause training divergence at long context.

### The fix

Two changes:

1. **Symmetric erasure.** Replace $(I - \beta_t k_t k_t^\top)$ with a symmetric construction that also acts symmetrically on the write side, making the compound update normal.
2. **Decay-regulated residual writes.** Scale the residual write by the same decay that governs erasure, so the two cannot drift out of balance.

With these, the authors prove an $O(\sqrt{T})$ upper bound on $\|S_t\|$ — matching the sub-linear growth of softmax attention's effective context size, and sufficient to prevent divergence.

## Why it matters

- **Explains a persistent empirical headache.** Training collapses in GDN / DeltaNet-style models at long context have been reported as mysterious "doesn't scale" failures. Reframing them as a textbook non-normal stability problem makes the fix principled.
- **Quality wins.** At 1.6B parameters, Stable GDN-2 improves **128K RULER average by +6.80** over GDN-2 (pure recurrent) and **+0.62 downstream accuracy** in the hybrid attention/recurrent setting.
- **Cheap to apply.** The fix is a few lines in the attention block — no extra parameters, no new data.
- **Generalizes.** The non-normality diagnosis applies to *any* gated linear attention with a delta rule; expect similar fixes imported into GLA / Mamba-2 variants.

## Gotchas & tricks

- **Non-normality $\ne$ spectral radius.** You cannot diagnose GDN training collapse by looking at eigenvalues of the step operator alone — they can all have magnitude $< 1$. The pseudospectrum is the diagnostic.
- **Hybrid settings mask the problem.** If attention layers are interleaved with GDN layers, the attention layers reset the state implicitly; the collapse mode mostly shows up in pure-recurrent configurations.
- **RULER is the canonical signal.** Short-context eval (MMLU etc.) is almost unchanged; the gains are concentrated at 32K–128K.
- **Keep the decay gate warm.** If $\beta_t$ saturates near 0 or 1 for long stretches the compound operator behaves pathologically; a mid-training decay-gate temperature trick helps.
- **Kernel support is thin.** Most FlashAttention-style kernels don't yet support delta-rule linear attention; the authors provide a reference implementation but expect slower-than-attention wall-clock until kernels catch up.

## Sources

- Paper: *Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability* — Zhang et al., MemTensor, 2026 — [arXiv:2611.34051](https://arxiv.org/abs/2611.34051).
- Paper: *Gated Linear Attention Transformers with Hardware-Efficient Training* — Yang et al., 2023 — GLA ancestor.
- Paper: *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* — Schlag et al. — DeltaNet origin.
- Background: Trefethen & Embree, *Spectra and Pseudospectra* — the non-normal-operator machinery the stability analysis relies on.
