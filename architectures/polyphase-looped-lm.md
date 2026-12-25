# Polyphase Looped Language Model
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A looped-transformer variant that replaces the usual *point estimate* of the latent state with an *ensemble* of phase-shifted estimates computed in one forward pass. Sinusoidal phase embeddings select K nearby states, the block is applied to each, and the resulting next-token distributions are averaged. Beats the Parcae looped baseline from 140M to 1.3B across LAMBADA, CORE, ARC, HellaSwag, PIQA, BBH, and GSM8K / MATH-500 after math post-training.

**Prereqs:** [transformer-block.md](transformer-block.md), [../fundamentals/sinusoidal-encoding.md](../fundamentals/sinusoidal-encoding.md)
**Related:** [../fundamentals/rope.md](../fundamentals/rope.md)

---

## What it is

Looped transformers unroll the same transformer block multiple times to build a deeper effective computation out of a constant parameter budget. The "state" between loops is a hidden representation that the block refines each iteration. Standard looped models (Universal Transformer, Parcae) collapse this to a single point estimate per token position.

Polyphase treats that point estimate as one Monte-Carlo sample from an implicit distribution over nearby states, and estimates the distribution's prediction directly.

---

## How it works

Within one forward pass at a given loop depth $t$:

1. **Phase sampling.** Add K sinusoidal phase embeddings $\phi_1, \ldots, \phi_K$ to the current latent state $h_t$, producing K phase-shifted variants $h_t^{(k)} = h_t + \phi_k$. The phases are fixed (deterministic), chosen to tile a small neighborhood of the state.
2. **Shared block application.** Apply the (shared) looped block to each $h_t^{(k)}$ independently, getting K refined states $h_{t+1}^{(k)}$.
3. **Output averaging.** At output time, project each $h_{t+1}^{(k)}$ to a next-token distribution and average the distributions (not the states) to get the model's prediction.

K is small (4–8 is typical) so the compute cost is a bounded multiple of the base looped model — all in one forward pass, no autoregressive branching.

---

## Why it matters

- **Test-time compute scaling without CoT.** More phase samples = more effective FLOPs per token, with strictly better calibration — similar in spirit to diffusion or speculative decoding but applied inside a single pretrained forward pass.
- **Parameter-efficient.** No extra weights beyond the sinusoidal phase embeddings; all the gain comes from how the single shared block is used.
- **Compatible with other loop tricks.** Can stack with early-exit or variable loop count without changing the phase mechanism.

Across 140M–1.3B, lower validation loss and higher LAMBADA / CORE than Parcae. Post-training gains persist on GSM8K and MATH-500 at 370M+.

## Gotchas & tricks

- **Averaging distributions, not states.** Averaging in output space is what makes this an ensemble; averaging latent states collapses back to a point estimate.
- **Phase schedule.** Too tightly packed phases give correlated samples (no gain); too far apart leaves the training distribution. The paper's schedule tiles a small ball around the current state.
- **Loop count × phases is compute.** Both are multipliers on the base block cost. Pick based on compute budget and downstream metric.
- **Sinusoidal choice matters.** Random phases work worse than sinusoidal — the structure provides stable coverage across layers.

## Sources

- Paper: *Polyphase Looped Language Models* — Wang, Geng, Chen, Sun, Wang, Ge, 2026 — [arXiv:2612.39608](https://arxiv.org/abs/2612.39608).
