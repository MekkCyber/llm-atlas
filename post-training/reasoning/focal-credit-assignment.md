# Focal Credit Assignment (FocalRL)
*Depth — local, repair-based credit assignment for long-horizon agentic RL.*

**TL;DR:** Outcome-only RL for 20–50-step agents gives every action in a trajectory the same advantage, which is a very noisy learning signal. FocalRL inserts *focal* credit assignment: an LLM locator picks the consequential error steps, the trainer restarts from the state just before each error, samples short continuations, scores them against repair rubrics, and mixes these local advantage groups with the standard full-trajectory outcome group in a GRPO-style update. Reported to lift a 9B deep-research agent to 57.9% on BrowseComp.

**Prereqs:** [../grpo.md](../grpo.md), [../_rl.md](../_rl.md), [../rlvr.md](../rlvr.md)
**Related:** [long-cot-rl.md](long-cot-rl.md) · [prm.md](prm.md) · [orm.md](orm.md) · [../../systems/partial-rollouts.md](../../systems/partial-rollouts.md)

---

## What it is

A credit-assignment scheme for long-horizon LLM agents trained with outcome rewards (BrowseComp, GAIA, SWE-bench). Outcome-only GRPO broadcasts a single advantage over every token in a 50-step trajectory, so the gradient at each action point is dominated by unrelated actions. FocalRL narrows the credit window: for each run, find the handful of steps where the trajectory actually goes wrong, and generate a local advantage estimate specifically for *those* steps.

## How it works

1. **Run a full trajectory** with the current policy against the environment. Record the outcome reward $r_{\text{out}}$ and keep the environment state at each step (most browsing/coding envs are checkpointable).
2. **LLM locator** reads the trajectory and picks $k$ consequential error steps (typically $k \in [1, 4]$). Prompted with the trajectory and the final outcome, the locator outputs step indices and a short rubric for each ("here you should have called `search` instead of continuing to reason").
3. **Local repair rollouts.** For each flagged step $t$, restart from the recorded pre-step state, sample $G$ short continuations (a few steps each), and score them against the step's repair rubric to get local rewards $r_{\text{loc}, i}$. Compute group-relative advantages over this local group.
4. **Mixed update.** Combine the full-trajectory outcome group (standard GRPO over $r_{\text{out}}$) with the per-error local groups. The policy sees two kinds of advantage: outcome-level across the whole trajectory, and focal-level at the repair points.

Tokens outside the focal windows receive only the diluted outcome advantage; tokens inside receive both. The locator is a frozen (or periodically-updated) LLM; the repair rubrics are short and the scoring model is lightweight.

## Why it matters

- **Attacks the right problem.** For 50-step agents, outcome-only credit is the dominant source of noise — not reward shape, not exploration. Narrowing credit to 2–4 steps per trajectory is where the signal is.
- **Deterministic restart is cheap.** Modern browsing and SWE environments are state-checkpointable, so sampling short continuations from an interior state costs a fraction of a full rollout. The system has to move only KV cache and env state, not re-execute the whole trajectory.
- **Composable with GRPO.** Nothing in the update replaces GRPO — focal advantages add to outcome advantages. Any existing RLVR stack can bolt this on by adding (locator, restart, local sampler) alongside the outcome rollout path.
- **Avoids learned value nets and dense PRMs.** You don't need a process reward model with per-step scores; the locator produces a sparse set of windows, and the rewards are rubric-graded inside those.

## Gotchas & tricks

- **Locator biases training.** The locator is an LLM, which has its own failure modes. A locator that consistently picks "late-trajectory tool-call steps" biases the whole update that way. Check locator coverage across step types and reward against a reference set.
- **Window size matters.** Too short (1–2 steps) and the continuations don't produce enough reward signal variance to form useful advantages; too long and you've rebuilt the outcome-only group. Paper's sweet spot sits around 3–5 continuation steps.
- **Advantage weighting.** Outcome advantages and focal advantages aren't on the same scale by default. Normalize per-group before combining, or the focal signal can either dominate or get washed out.
- **State restart is the critical system piece.** Without a replayable env state, FocalRL collapses into "generate alt trajectories from the start" — losing most of the compute win. Design your env wrapper for interior restart first.
- **Attribution to Kimi-style curation.** Prompt pools curated with [../rl-prompt-curation.md](../rl-prompt-curation.md) already drop "guessable without CoT" prompts; FocalRL gains show up most on the prompts that survive that filter.
- **Locator ≠ monitor.** The locator sees ground-truth outcome, so it can hindsight-reason about which step was wrong. Don't confuse it with online process monitors used at inference time.

## Sources

- Paper: *Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning* — Tang et al., 2026 — arXiv [2612.37570](https://arxiv.org/abs/2612.37570).
- Related: [prm.md](prm.md) — dense per-step process rewards; FocalRL is the sparse-window alternative.
- Related: [../grpo.md](../grpo.md) — the baseline update FocalRL extends.
