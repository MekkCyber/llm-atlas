# SMAT (Self-Managing Agent Teams)
*Depth — decentralized multi-agent protocol where every member can reshape the team.*

**TL;DR:** A symmetric multi-agent protocol in which every agent can hire teammates, retire teammates, pause or resume work, and update the shared workspace. No fixed orchestrator, no fixed team size, no predefined roles — the topology is itself a decision variable the agents make as they work. Beats orchestrator-led and fixed-size decentralized teams at matched cost.

**Prereqs:** [agents/README](README.md)
**Related:** (no agent-topology taxonomy yet)

---

## What it is

A team-of-agents design pattern. The management primitives — *spawn*, *retire*, *suspend*, *resume*, *update_shared_context* — are tool calls that every agent has access to, not privileges concentrated in an orchestrator. Agents decide at each step whether to produce work or to reshape the team doing the work.

## How it works

Each turn, any active agent samples an action from its policy (the same backbone LLM for all agents). The action space augments the usual tool-calls with:

```
spawn(sub_task_description) -> agent_id      # hire
retire(agent_id)                             # fire
suspend(agent_id) / resume(agent_id)         # pause/resume
update_shared(content)                       # edit the team's shared workspace
observe_team() -> { active: [...], suspended: [...] }
```

A simple scheduler advances active agents round-robin (or interleaves them with a coordinator-free priority) until a termination condition on the shared workspace is met. Cost is tracked globally; the comparison baselines are matched by *total* model calls across the team.

## Why it matters

Multi-agent harnesses have drifted toward hard-coded patterns (planner → coder → critic, or static N-way debate). SMAT argues the team structure should emerge from the team's own actions, and reports gains on ProgramBench, SWE-sweep, and Terminal-Bench 4.1 against three strong baselines at matched cost. A standout live result: an SMAT team built an SMT solver from scratch in three hours that outscored the SMT-COMP 2026 track winners on the team's local evaluation.

## Gotchas & tricks

- **Budget runaway risk.** Any agent can spawn. The paper reports working defaults for maximum active team size and per-spawn cost accounting; ablating these is critical.
- **Shared workspace design** carries most of the coordination. Append-only logs with conflict-free edits worked better than freeform shared memory.
- **Model capability floor.** Weak backbones fall into pathological hire/fire loops. The reported gains require a frontier-class base.
- Compares to orchestrator-led teams (clear leader) and fixed-size decentralized teams (debate) — not to single-agent + more tokens. Cost matching is the load-bearing claim.

## Sources

- Paper: *Self-Managing Agent Teams: Achieve Collective Intelligence* — Microsoft Research Asia, Huazhong University of Science and Technology, Fudan University — 2026 — [arXiv:2612.34628](https://arxiv.org/abs/2612.34628)
