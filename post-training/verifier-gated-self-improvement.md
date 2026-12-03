# Verifier-Gated Self-Improvement
*Depth — close the loop between a program-level verifier and both (a) rejection-sampling fine-tuning data and (b) the agent harness that writes the program, as in VideoRSI.*

**TL;DR:** When an LLM writes a program (code, scene description, tool-call plan) that drives an opaque downstream system (a renderer, a simulator, a compiler), the rewarding signal shouldn't be raw output quality — it should be *whether the downstream behavior matched the program's intent*. A faithful program verifier enables two self-improvement loops that compose: rejection-sampling SFT on verified trajectories, and verifier-gated evolution of the harness that writes those programs. VideoRSI shows this moves a 27B open director within reach of a frontier closed model on code-to-video.

**Prereqs:** [rlvr.md](./rlvr.md), [rejection-sampling.md](./rejection-sampling.md)
**Related:** [grpo.md](./grpo.md) · [rl-prompt-curation.md](./rl-prompt-curation.md) · [reasoning/long-cot-rl.md](./reasoning/long-cot-rl.md)

---

## What it is

A training recipe for LLM "directors" — models that emit a program that another system executes. The downstream system is treated as a black box; the verifier runs on the *program's intent vs. the execution's observed state*, not on the raw output.

Two artifacts to improve:
- The **director** — the LLM that writes the program.
- The **harness** — the scaffolding around the director that decides what programs to attempt (prompting, retries, planning).

Both are driven by the same verifier.

## How it works

1. **Define a verifiable intermediate.** For VideoRSI this is a 4D state of objects and the camera over time, which can be extracted from both the program (ground truth) and the executed video (predicted via tracking). A mismatch means the program was not faithfully rendered or the program was internally inconsistent.
2. **Collect trajectories.** The director writes a program, the downstream system executes it, the verifier produces a scalar fidelity score per trajectory.
3. **Rejection-sampling SFT.** Keep only verified trajectories (fidelity above a threshold) and fine-tune the director on them — a standard rejection-sampling recipe, but on *program-execution pairs*, not Q-A pairs.
4. **Harness evolution.** Treat the harness as code / prompt that can be edited. Propose edits (new sub-goals, new retry strategies, new planning templates), run the new harness on a held-out set, keep edits whose verified-trajectory yield improves.

Ablations in VideoRSI show *both* loops are necessary: SFT alone plateaus once the director saturates on the data the harness produces; harness evolution without SFT drifts.

## Why it matters

- **Right place to put the verifier.** Verifying the program's intended semantics is cheaper and less hackable than verifying the final pixels/behavior. It also localizes the credit: if the video didn't match, you know whether the program was wrong or the renderer failed.
- **General pattern.** The same loop structure applies to any domain with an LLM-written program and an opaque executor: scientific-code generation + a simulator, tool plans + a tool runtime, 3D scenes + a renderer, SQL + a database.
- **Compounds.** Each round of harness evolution shifts the data distribution the director trains on; each round of SFT raises the floor the harness can build on. The compounding is why both loops close rather than one.

## Gotchas & tricks

- **Verifier must match the execution's observable state.** If the renderer changes an object's position by physics (collision, gravity), the verifier has to tolerate that or the program is unfairly penalized. Calibrate on known-good pairs.
- **Harness evolution can over-fit.** An edit that improves the held-out verifier score can still hurt real quality if the verifier has blind spots. Hold out a *semantic* eval (human or judge-LLM) separately.
- **Rejection-sampling thresholds drift.** As the director improves, a fidelity threshold that used to filter 90% of attempts filters 20%. Re-tune per round.
- **Program complexity ceiling.** The verifier works as long as program intent is extractable. If the director starts emitting programs the verifier can't parse, the whole loop silently breaks — monitor parse-failure rates.
- **Different from PRM/ORM.** This is not a learned reward model on reasoning traces; it is a deterministic program verifier. Closer to RLVR, except the verifiable property is *program-execution faithfulness*, not final-answer correctness.

## Sources

- Paper: *VideoRSI: Verifiable Self-Improvement for Code-to-Video Generation* — Chen et al., 2026, arXiv 2611.38151.
- Related: [rlvr.md](./rlvr.md) (verifiable-reward family), [rejection-sampling.md](./rejection-sampling.md) (SFT-data recipe this generalizes).
