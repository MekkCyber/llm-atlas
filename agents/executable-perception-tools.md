# Executable Perception Tools

*Depth — agent-side perception stored as small, self-checking executable routines that co-evolve with text task experience through structured execution feedback.*

**TL;DR:** Agent memory is usually a text transcript, which forgets the grounding behind each observation. Executable perception tools store perception as small routines **the agent can run again** — each with a built-in success check — alongside a text store of task experience. Obs2Act updates *both* stores from structured subtask execution records and reports +40 pp real-robot success over text-only memory after three co-evolution rounds, with transfer across camera shifts, object shifts, unseen visuotactile tasks, and lighter executor models.

**Prereqs:** [README](README.md)
**Related:** [tool-call-policy-languages](tool-call-policy-languages.md), [../post-training/rejection-sampling](../post-training/rejection-sampling.md)

---

## What it is

Two complementary stores:

- **Text task experience.** Natural-language records of what strategy worked for a task class, with provenance back to specific trajectories.
- **Executable perception tools.** Small code routines (typically Python) that run a vision or multimodal check — "is the handle facing me", "did the lid close" — and return a result plus a success indicator.

The two stores update together. A subtask run produces a structured execution record (goal, inputs, perception calls, outcomes, success); that record is folded back into both stores in a co-evolution loop.

## How it works

Per subtask execution:

1. **Plan** from text task experience: select strategy + required perception tools.
2. **Run** the plan. Each perception check is a tool call; its self-check returns whether the observation satisfied the precondition.
3. **Record** a structured execution trace: `{goal, plan, tool_calls, observations, success_flags, final_outcome}`.

Co-evolution rounds:

- **Perception-tool updates.** Failures with ambiguous observations trigger a tool-authoring pass: the LLM proposes a refined perception routine (sharper threshold, extra view, different sensor fallback) with its own self-check; the new tool is added to the store.
- **Text-experience updates.** Successful traces promote their underlying strategies; failed traces annotate the text store with explicit conditions where the strategy fails.

Because perception is code, not a frozen LM call, the agent can *re-evaluate* its past observations later, which is what enables transfer to shifted cameras and objects.

## Why it matters

- **Durable grounding across sessions.** Text transcripts lose perceptual context; executable tools let the agent re-verify observations on new deployments.
- **Compounding improvement.** Three co-evolution rounds materially raise success; the mechanism is the explicit split between *what to do* (text) and *how to see* (code).
- **Robust transfer.** Camera shifts and new tasks don't invalidate text strategies if the perception tools' self-checks still pass, which they often do when authored with mild robustness.
- **Lighter executor viable.** Because perception is externalized to code, the executor LM can be smaller without losing grounding quality.

## Gotchas & tricks

- **Self-checks are mandatory.** A perception tool without a self-check is just an unreliable sensor — the co-evolution loop depends on being able to tell when a tool misreads.
- **Tool proliferation.** Without pruning, the store accumulates near-duplicate routines. Periodic consolidation (merge, canonicalize) keeps retrieval fast.
- **Audit code before executing.** Co-evolution writes code that the agent then runs. Sandbox and review for safety, especially outside simulation.
- **Not all perception is code-expressible.** Open-ended scene description still needs LM calls; executable tools shine for structured, verifiable checks.
- **Co-evolution converges, then plateaus.** Expect diminishing returns past 3–5 rounds unless the task set broadens.

## Sources

- Paper: *Obs2Act: Co-Evolving Reusable Tools and Task Experience from Structured Execution Feedback* — Zhong et al., 2026 — [arXiv:2612.40783](https://arxiv.org/abs/2612.40783).
- Background: Voyager-style skill libraries (Wang et al., 2023) — text-only skill accumulation that executable perception extends with grounded self-checks.
