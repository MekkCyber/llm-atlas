# Tool-Call Policy Languages

*Depth — formal languages for constraining LLM agent tool use that let the system *steer* models toward valid actions instead of only refusing invalid ones.*

**TL;DR:** Production tool-using agents are usually wrapped in a guardrail that either allows or refuses each tool call. A pure refusal wastes the model's next turn. A **policy language** encodes both the *ordering* of tool calls and the *data values* that must flow between them, letting the guardrail compute concrete fixes — valid arguments, prerequisite calls, missing dependencies — and hand them back as structured feedback. The exemplar in current literature is WO-TDL (Workflow–Temporal Data Logic) from SteerGen.

**Prereqs:** [../safety/cot-monitoring](../safety/cot-monitoring.md)
**Related:** [../safety/_attacks](../safety/_attacks.md), [../safety/safety-case](../safety/safety-case.md)

---

## What it is

A tool-call policy is a predicate over the agent's *trajectory* — the sequence of tool calls and their arguments — rather than over a single call in isolation. Policy languages vary in what they can express; two useful axes:

- **Temporal ordering.** "Tool B may be called only after Tool A with the same account ID." Pure regex over tool names captures this partially; linear temporal logic (LTL) or a workflow DAG captures it cleanly.
- **Data-value dependencies.** "The `user_id` argument of Tool B must equal a value Tool A returned earlier in this trajectory." This cannot be expressed in pure ordering logic — it needs variables bound across steps.

WO-TDL combines both: temporal ordering constraints plus named data variables threaded through a workflow graph.

## How it works

Each step of the agent is checked against the policy:

```
trajectory = [(tool, args, result), ...]
proposed   = (tool_next, args_next)

violation = policy.check(trajectory, proposed)
if violation is None:
    execute(proposed)
else:
    feedback = policy.suggest_fix(violation, trajectory)
    agent.respond_with(feedback)   # structured, machine-readable
```

The **suggest_fix** step is what distinguishes a policy language from a refusal filter. Because the policy knows *why* the call is invalid, it can return one of:

- The prerequisite step the agent missed (temporal violation).
- The exact set of permitted argument values (value constraint violation).
- The field whose provenance is wrong, pointing to the earlier call it should have come from.

The agent reads this as tool-return-shaped feedback, not a refusal string, so it can act on it next turn.

## Why it matters

- **Turn-budget efficient.** A refused + retry round-trip costs two model turns. Policy-languages collapse it to one: reject + suggest + agent re-emits the fixed call in the next turn.
- **Trajectory-level safety.** Data-value dependencies are where many real-world agent bugs live (wrong user id passed to delete, wrong file id to overwrite). Turn-by-turn permission filters catch none of these.
- **Bridges policy authoring and model behavior.** A policy expressed in WO-TDL is auditable by humans and consumable by the model via structured feedback — the same artifact serves governance and training.
- **Foundation for agent RL.** Rejected-with-fix trajectories are high-value training data for process-level reward models.

## Gotchas & tricks

- **Expressiveness vs. decidability.** Full temporal logic with unbounded quantifiers over data is undecidable; practical policy languages restrict to bounded workflows.
- **Policies drift from reality.** Tool schemas and backend semantics change; a stale policy becomes a source of false rejections. Version policies alongside tool schemas.
- **Suggest-fix bias.** The policy's suggested alternative shapes model behavior in ways you may not have intended — audit suggestions, not only rejections.
- **Doesn't replace output-content filters.** A policy says "this call is legal under the workflow"; it does not say "the content returned is safe". Compose with output moderation.
- **Latency.** Checking a trajectory against a workflow grows with trajectory length; cap or compress trajectory history for long-running agents.

## Sources

- Paper: *Don't Just Flag Errors, Show Models a Way Forward — SteerGen: Steering LLM Agents with Data-Temporal Policies* — Banerjee, Sunder, Xu, Singh, 2026 — [arXiv:2612.39241](https://arxiv.org/abs/2612.39241).
- Background: linear temporal logic over program traces (LTL), workflow policy enforcement systems (BPEL, OPA Rego).
