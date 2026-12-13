# CAFE: Stagnation-Aware Agentic SAE Explanation
*Depth — an SAE-feature explainer agent that stops the moment a running progress score flatlines, and verifies candidates by how much they shift the model's output logits (TokenChange).*

**TL;DR:** Labelling SAE features at scale means running an agentic hypothesis-and-test loop for every feature, which burns tokens at a near-constant rate per feature. **CAFE** replaces a fixed iteration budget with an **early-stopping rule** driven by a progress score, and uses an output-side verifier (**TokenChange** — how the feature actually moves logits) for the final decision. Token spend drops substantially while explanation quality stays competitive.

**Prereqs:** [README.md](README.md), [../agents/README.md](../agents/README.md)
**Related:** [README.md](README.md)

---

## What it is

Agentic SAE explainers (e.g. SAGE) iterate: propose a hypothesis for what a feature represents, construct a test (prompts that should / should not fire it), measure, refine. Most useful information arrives in the first handful of iterations, but a fixed budget keeps the loop running long after returns have vanished.

CAFE adds two pieces on top:

1. **Stagnation-aware early stopping.** A running progress score watches how much the hypothesis is still changing / improving. When improvement flattens for several steps, the loop exits.
2. **TokenChange verification.** Rather than scoring explanations by activation similarity on fresh prompts (what the feature fires on), CAFE perturbs the feature and measures how much the model's output distribution shifts — i.e. what the feature *causes*. Explanations that pass TokenChange are kept.

## How it works

For each feature $f$:

1. Agent proposes an initial explanation $e_0$ based on top-activating prompts.
2. Iteration $i$:
   - Generate test prompts predicted to / predicted not to fire $f$.
   - Measure activations; compare to predictions.
   - Update progress score $p_i$ — a smoothed combination of hit rate change and explanation edit distance.
   - If $p_i - p_{i-k} < \epsilon$ for some window $k$, mark the loop stagnant and break.
3. **TokenChange test.** Ablate (or amplify) $f$ on a held-out prompt set and record the shift in top-$k$ output logits.
4. Accept the explanation if TokenChange exceeds a threshold matching the semantic prediction; otherwise return "uncertain" rather than a bad label.

## Why it matters

- **Cost-efficient at scale.** On SAEs for Gemma-2-2B and Llama-3.1-8B-Instruct, token use drops substantially vs the SAGE baseline while explanation quality is comparable. Ablations show adaptive stopping beats any fixed iteration count.
- **Causal, not correlational.** TokenChange ties the explanation to the feature's downstream effect, which is the quantity practitioners actually care about (intervention safety, steering) rather than activation co-occurrence.
- **Elastic cost.** Labelling scales with information gain, not budget, so large SAE libraries become tractable.

## Gotchas & tricks

- Stagnation thresholds depend on the agent's variance — tune $k$ and $\epsilon$ on a calibration set, not blindly.
- TokenChange is sensitive to the perturbation magnitude; pick it to be in the feature's dynamic range, not a saturated value.
- Features with very low activation frequency produce noisy progress scores; cap how early stagnation can be declared.
- Not a replacement for human audit on safety-critical features — treat labels as triage, not ground truth.

## Sources

- Paper: *Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping* — Han et al., 2026 — [arXiv:2612.17119](https://arxiv.org/abs/2612.17119)
- Baseline: SAGE (agentic SAE feature explainer).
