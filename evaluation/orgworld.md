# ORGWorld

*Depth — benchmark for LLM agents as collaborative coworkers in realistic multi-role company environments.*

**TL;DR:** A live, multi-role company-simulator benchmark that evaluates LLM agents as **standing coworkers**, not one-shot taskers. Agents integrate into realistic workflows (meetings, docs, tool chains, hand-offs) across engineering, product, and ops roles over multiple in-sim days, and are scored jointly on task outcome and process (communication fidelity, hand-off, accountability). Frontier agents fall short on multi-day, multi-role workflows — the collaboration failures that one-shot benchmarks miss.

**Prereqs:** (none — this is a new eval class)
**Related:** [../agents/README.md](../agents/README.md), [README.md](README.md)

---

## What it is

A benchmark that treats the agent under test as a **colleague** in a simulated company, not as a solver of isolated tasks. The sim:

- Has multiple roles (engineer, PM, designer, ops) populated by LLM-driven NPCs.
- Runs a workflow that spans multiple in-sim days (standups, reviews, hand-offs, follow-ups).
- Maintains long-running state: documents, chat history, open issues, meeting notes.
- Scores the agent on **both** outcome metrics (did the task ship) and process metrics (communication, hand-off, accountability, role fidelity, unsolicited action).

## How it works

- **Environment.** A multi-role simulated company; NPCs are LLM-driven coworkers with their own personas and responsibilities.
- **Agent interface.** The agent participates through the same channels as NPCs: messaging, documents, tool calls, meetings. No privileged access.
- **Task set.** Multi-day workflows that require integration with multiple colleagues. Example: ship a feature from PM brief → eng spec → code change → QA → release. Each stage has hand-offs the agent must honor.
- **Scoring.**
  - Outcome: did the deliverable meet spec?
  - Process: did the agent communicate changes, ask clarifications, respect role boundaries, update status?
- **Ablations.** Isolating single stages lets the eval attribute failure to specific coworker-interaction modes.

## Why it matters

- **Agent evals have to grow up.** Tool-use benchmarks measure the equivalent of "can you code one function"; coworker benchmarks measure "can you hold a seat on a team for a month." As deployments shift toward standing agent seats, the latter is what matters.
- **Surfaces the right failure modes.** Context carry-over across days, role fidelity (not stepping on a colleague's turf), hand-off hygiene (telling the next person what they need), unsolicited action (knowing when *not* to do something) — none of these show up on short task benchmarks.
- **Frontier gap is wide.** Even top models fall well short, which both calibrates expectations for current agent deployments and gives a concrete target for improvement.

## Gotchas & tricks

- **NPC quality is a confound.** LLM-driven coworkers are themselves LLMs; their behavior sets the environment distribution. A weak NPC produces weak hand-offs, which scores the agent's hand-off ability on a moving target. The paper documents the NPC stack; replication depends on holding that fixed.
- **Scale of workflow matters.** Multi-day tasks are expensive to run; cost scales with episode length × model size × number of roles. Budget accordingly.
- **Process scoring is subjective.** Rubrics for "good hand-off" are richer than "did it ship." Expect calibration work on the rubric before the numbers stabilize across labs.
- **Not a capability benchmark.** ORGWorld measures collaboration in a specific fictional company; a lift here doesn't necessarily translate to every real-world company structure. Use it as a *shape* detector, not a universal yardstick.
- **Scores reward inaction when that's correct.** Sometimes the best coworker move is "don't do anything, wait for the hand-off." Benchmarks that penalize idling will mis-rank agents on this.

## Sources

- Paper: *ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments* — ORGWorld Team (SecondAct, Shanghai AI Lab, U. Macau, Zhejiang, Westlake, Tianjin, NUS, Nanjing, CUHK), 2026 — [arXiv 2612.04464](https://arxiv.org/abs/2612.04464).
- Context: predecessor agent evals — AgentBench, TheAgentCompany, SWE-bench — measure narrower, one-shot slices of the same agent-capability space.
