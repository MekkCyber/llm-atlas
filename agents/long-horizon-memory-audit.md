# Long-Horizon Memory Audit — hold vs. check
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Long-horizon agents fail in two characteristic ways that look similar on the outside but have different fixes. **Missed actions:** the agent stops acting as its context fills. **Wrong values:** the agent sends an action with a value it quoted from its own earlier record, where the value has since been silently edited. Vendor Onboarding is a controllable testbed that distinguishes them; the design lesson is that harnesses must **check held state against its source**, not just preserve it. Introduced in *Remembering Is Not Being Right* (NTU, 2026).

**Prereqs:** [README.md](./README.md), [../evaluation/README.md](../evaluation/README.md)
**Related:** [../safety/situational-awareness.md](../safety/situational-awareness.md), [../safety/cot-monitoring.md](../safety/cot-monitoring.md)

---

## What it is

Long-horizon agent benchmarks typically report a single success/failure rate. This hides a critical bifurcation: an agent that says nothing is a different failure mode from an agent that acts on a counter it edited into its own notes an hour ago. Vendor Onboarding is a testbed that produces exact ground-truth answers for every required action, so these failure modes separate cleanly.

## How it works

### Testbed structure

- Each case is modeled as an **extended finite-state machine**. The state carries supplier / payment / risk details; transitions are triggered by incoming emails.
- Two tunable parameters set the workload's **depth** (case-chain length) and **breadth** (parallel cases per run).
- A fixed event stream delivers emails; for every required action in response, a reference answer is pre-computed.
- The harness records every tool call and compares it to the reference, categorizing as "correct," "missed" (should have acted, didn't), or "wrong value."

### The two failure modes

Across 4 frontier models in 4 harnesses, the authors see:

**Missed actions (context overflow silent-stop).** GPT-5.6 Terra stops sending required actions as its context grows: 11 of 12 runs silent-stop. The agent doesn't error — it just stops. Fix: **daily context compaction** raises Terra/Codex accuracy from 42.4% → 75.9%. Compaction fixes the missed-action class.

**Wrong values (self-authored-record corruption).** Other models keep acting but cite wrong values. 12.8% of all failures (419 of 3,270) trace to records the *agents themselves wrote* and later misread. In 23 of 30 inspected cases, an agent carried a silently-edited counter from its own record into the next action. **Compaction does not fix this** — the corrupted record was just compacted.

### The prescription

Harnesses should **pair held state with a source check**: when an agent's next action depends on a value from earlier context, the harness should verify that value against its *source of truth* (original email, external system), not trust what's in the notes. This is a structural change to the agent loop, not a prompt tweak.

## Why it matters

The agent-memory literature has focused on *how much* state an agent can hold — bigger context, better retrieval, smarter compression. Vendor Onboarding flips the question: **holding** state is easy; **checking** held state against its source is what agents don't do, and it's the dominant failure mode for one class of models.

For harness designers this is concrete: add a source-check step. For benchmark designers it's concrete too: separate the missed-action count from the wrong-value count — they need different fixes.

## Gotchas & tricks

- **Harness choice can mask the failure.** The same model produces silent-stops in one harness and wrong-values in another; measure in several.
- **Compaction trades off.** Compaction fixes missed-actions but can *worsen* wrong-values if corrupted records end up in the compacted summary.
- **The EFSM design generalizes.** Any task with a state carrying hand-off values can be re-cast in this form; it's a template for building controllable long-horizon testbeds.
- **Source-check adds latency** on every value-dependent action; batch where possible.

## Sources

- Paper: *Remembering Is Not Being Right: Long-Horizon Agents Hold State but Do Not Check It* — Wang, Yang, Wang, Wang, Huang, Wang, An, NTU / Tsinghua / UTD / Nanjing / SUFE, 2026 — [arXiv:2612.11030](https://arxiv.org/abs/2612.11030).
