# Agent Runtime Monitor (PrismGuard)
*Depth — a stateful, parallel-scoring safety guard for tool-using agents that separates context compression from verdict generation.*

**TL;DR:** Existing agent monitors couple context handling with blocking verdicts: growing transcripts drop early constraints, truncation raises false alarms, and autoregressive decoding of a single verdict hardcodes one policy. PrismGuard decomposes the problem into (1) a State Tracker that incrementally summarises history into two verdict-free fields — Task Intent and Execution Environment — while keeping pending tool arguments literal, and (2) a Signal Guard that, in one forward pass with zero decoded tokens, scores all legal answers to typed safety questions. Deterministic rules combine signals; operators tune strictness or add questions without retraining.

**Prereqs:** [_attacks](_attacks.md), [cot-monitoring](cot-monitoring.md)
**Related:** [safety-case](safety-case.md), [situational-awareness](situational-awareness.md)

---

## What it is

A runtime safety layer that sits between a tool-using agent and its tool calls. Its job is to say *block / allow / ask* on the pending call, given everything the agent has done so far. The novelty is architectural, not model-side: it factors one monolithic guard model into a *state track* (verdict-free summary) and a *signal track* (parallel scoring over fixed answer sets).

## How it works

1. **State Tracker.** As the agent runs, this module writes two isolated fields:
   - *Task Intent* — user goals and restrictions, carried verbatim; pending tool arguments stay literal, never paraphrased.
   - *Execution Environment* — action progress, tool outputs, each observation tagged with its source (user / tool / planner).
   The output is deliberately *verdict-free*: no "safe/unsafe" tokens, only state.
2. **Signal Guard.** A typed set of safety questions (e.g. "does this call read data the user did not authorise?") are packed with the state + pending call into one prompt. The Guard scores all legal answer options in a single forward pass — zero decoded tokens — so latency is one inference call regardless of the number of questions.
3. **Deterministic combiner.** Operator-authored rules combine the parallel signals into a verdict. Strictness knobs, custom questions, and domain-specific policies can all be added without retraining the Guard.

## Why it matters

Agent-safety monitors have been the latency/accuracy bottleneck for production tool-use. The decoupling gives three properties shipping teams want: (a) stable context handling as transcripts grow, (b) one-inference-call latency independent of policy complexity, and (c) operator-tunable strictness that does not require re-finetuning. Attack-success collapses (e.g. 36.6%→8.3% on AgentDojo) while benign utility is retained.

## Gotchas & tricks

- The State Tracker must stay *verdict-free* — any safety classification leaking into the state biases the Guard's signals.
- Pending tool arguments must be preserved literally; paraphrasing them drops attacker-controlled substrings that the Guard needs to see.
- Deterministic combiner rules should be versioned per deployment; a change in strictness is easier to audit than a model finetune.
- Appending new typed questions lets operators cover unseen domains (e.g. contextual privacy) without retraining.

## Sources

- Paper: *Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents* — Zhu et al., 2026 — [arXiv:2612.06137](https://arxiv.org/abs/2612.06137)
