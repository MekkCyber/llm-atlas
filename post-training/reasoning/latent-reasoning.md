# Latent Reasoning
*Depth — reasoning that happens in compact internal states rather than in explicit chain-of-thought tokens.*

**TL;DR:** Instead of writing a long chain-of-thought, the model does its lookahead in a handful of *latent* vectors that are decoded into actions but never printed. PLAR (Abaskohi et al., 2026) is the canonical example: compact latents distilled from a *privileged solver* that knows the true world state and the optimal plan, with an attention mask forcing actions to pass through them. On harder unseen visual puzzles, 10 latents per move beats a 486-token text world model by 28 points at a fraction of the compute.

**Prereqs:** [README.md](README.md), [../../fundamentals/attention.md](../../fundamentals/attention.md)
**Related:** [long-cot-rl.md](long-cot-rl.md), [mcts.md](mcts.md), [../_post-training.md](../_post-training.md), [../../multimodal/README.md](../../multimodal/README.md)

---

## What it is

A family of reasoning methods where the computation that selects the next action takes the form of *N* internal vectors ("latents") rather than *T* output tokens. Latents are optimised during training to encode lookahead or plan state; at inference they pass through the model's forward pass invisibly and feed the action head.

Latent reasoning trades *verbosity* for *inference cost* and is especially well-suited to multimodal agents whose output space is actions, not prose.

## How it works

Using PLAR as the archetype:

1. **Privileged solver.** During data collection, run a planner that has access to the ground-truth world state (board, map, physics) and compute the optimal plan.
2. **Latent targets.** Each group of *k* latents is trained to decode — via a lightweight auxiliary head — "the world state after one more planned move." With *L* latent groups, this encodes an *L*-step lookahead.
3. **Attention masking.** The action head is allowed to attend *only* to the latent slots (plus the current observation). This forces reasoning to flow through them.
4. **Persistent latents for partial observability.** Where the map is only visible at the start, a subset of latents persists across moves, acting as a memory for the hidden state.
5. **RL refinement.** After distillation, standard RL on sparse task reward polishes the policy.

## Why it matters

- **Compute-per-step wins.** PLAR reaches **60%** on hard unseen puzzles with **10 latents** per move; a text world-model baseline reaches **32%** using **486 tokens** per move.
- **Compute-matched reasoning.** The reasoning length axis is fully internal, so you can pay for more lookahead without spending output tokens the user has to parse.
- **Agent-friendly.** Action-head-only outputs sidestep "the CoT leaked the plan" failure modes and make the reasoning cheap to serve.
- **Privileged distillation.** Any task where you can simulate an oracle (games, physics) gives you an infinite source of latent targets.

## Gotchas & tricks

- Latents are *not interpretable* — unlike CoT, you cannot read why the agent acted. Debuggability and oversight weaken.
- Privileged-solver data is only available where you can simulate the ground truth; sim-to-real is the obvious friction.
- Latent lookahead collapses easily — if the auxiliary decoder is too strong, latents just memorise targets and generalisation drops. Keep the decoder lightweight.
- Attention masking is load-bearing: if the action head can look at observations directly without going through the latents, the latents learn nothing useful.
- Composes with RL, but naive RL on top of weak latents can overwrite the distilled lookahead — stagewise training with a small RL step is safer.

## Sources

- Paper: *Look Ahead, Speak Once: Latent Reasoning Distilled from Privileged Solver Plans for Long-Horizon Visual Puzzles* (PLAR) — Abaskohi, He, Joshi, West, Carenini, Vineet, 2026 — [arXiv:2612.15943](https://arxiv.org/abs/2612.15943)
