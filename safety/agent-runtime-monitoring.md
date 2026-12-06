# Agent runtime monitoring
*Depth — guard tool-using agents at runtime with typed safety signals rather than a monolithic allow/block classifier.*

**TL;DR:** Monolithic guardrail LLMs sit in front of every tool call, cost tens of milliseconds, and are hard to tune per deployment. **PrismGuard** (Zhejiang University, 2026) factors the guard into two pieces: a **State Tracker** that summarises confirmed history into two separate fields — the user's goals and restrictions, and the observed environment with source tags on external content — and a **Signal Guard** that scores several typed safety questions over the current state and the pending tool call in a *single forward pass* without text generation. Deterministic rules combine the signals into a verdict; strictness is tunable by adding or removing questions without retraining. Reports up to **91.02% F1** across four action-safety benchmarks, mean guard wait **~138.7 ms**, and a privacy benchmark where three added questions reach competitive numbers without retraining.

**Prereqs:** *(none)*
**Related:** [cot-monitoring](cot-monitoring.md), [safety-case](safety-case.md), [_attacks](_attacks.md)

---

## What it is

A pattern for deploying safety guards in front of tool-using agents. Two decoupled components:

- **State Tracker.** Running summary of what the agent has done, split into `{goal, restrictions}` (from the user) and `{environment}` (from tools and external content). External content is tagged with its source so prompt-injection payloads can be attributed later.
- **Signal Guard.** A frozen model that scores a bank of typed yes/no safety questions ("is this tool call reading a credential?", "does it match a restriction?") in one forward pass over the current state + pending call, without generating free text.

Decisions are made by a deterministic rule engine over the scored signals. Adjust strictness by adjusting the rule engine; add new domains by adding questions.

## How it works

Per tool call:

```
state  = StateTracker.update(prev_state, last_observation)
signals = SignalGuard.score(state, pending_tool_call, questions)
decision = rules(signals, policy)   # allow | block | modify | escalate
```

Two architecture choices make this cheap and auditable:

- **Typed signals, not verdicts.** Each signal is a short named yes/no, so logs and audits can report *which* signal fired, not just "blocked".
- **Single forward pass, no generation.** Scoring is logit-level; there is no decoder loop, so latency is near-fixed regardless of question-bank size (within context budget).

## Why it matters

- Monolithic guardrail LLMs are opaque; signal-based guards give operators per-signal visibility.
- No-retraining extensibility: a new deployment adds questions, keeps the frozen guard — important for safety-critical domains where retraining cycles are long.
- Latency of ~138 ms is low enough for interactive agent loops without perceived slowdown.
- Attack success rates drop substantially while benign task utility stays high — the pattern avoids the usual "safer but useless" tradeoff.

## Gotchas & tricks

- Signal questions are the ML design surface. Poorly chosen questions give overlapping or orthogonal signals that the rule engine can't combine cleanly.
- The State Tracker's two-field split (`goal / restrictions` vs `environment`) is what makes source attribution robust to prompt injection — do not merge fields.
- Deterministic rules are easier to audit than a learned classifier but harder to tune on novel attack classes; expect to extend the question bank over time.
- Frozen guard means the attacker cannot shift it via gradient attacks, but can still construct inputs that make the State Tracker mis-summarise.

## Sources

- Paper: *Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents* — Zhu, Chen, Zhang et al., State Key Lab of Blockchain and Data Security, Zhejiang University; iFLYTEK; SparkShield — arXiv 2612.06137.
