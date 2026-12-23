# Recursive Language Model (RLM)
*Depth — an agent paradigm where the LLM is trained to run inside a Python kernel and recursively spawn sub-agents.*

**TL;DR:** A recursive language model is an LLM trained to treat `python_exec`, `spawn_sub_agent`, and `context_compact` as first-class native actions — tools-as-code rather than schema-strict JSON tool calls. The model writes Python in a persistent kernel, calls tools from code, delegates subtasks to sub-agents (recursion), and compacts its context when near the window. Co-training the model with this harness (not just adapting it) is what defines an RLM.

**Prereqs:** [agents/README](../agents/README.md)
**Related:** [context-compaction](../agents/context-compaction.md), [intellect-4 case study](../case-studies/intellect-4.md)

---

## What it is

A model-plus-harness specification. The model is trained on trajectories that use a specific set of primitives:

- **Python kernel** that persists across steps (state carries, imports stay loaded).
- **Tools exposed as Python callables**, not as a separate JSON tool-call interface.
- **Sub-agent delegation** as a function call (`spawn_sub_agent(task)` returns a result); the sub-agent gets its own fresh context.
- **Context compaction** as an explicit action the model takes before window exhaustion — summarize and continue, while the Python kernel keeps background state alive.

The "recursive" part is spawning sub-agents of the same model that can themselves spawn — the harness is a recursion stack.

## How it works

Training-time counterpart (`nano-rlm`) and production harness (`prime-agent` in INTELLECT-4's case) use the same primitives so SFT and RL data match inference. At inference:

```
loop:
  action = model(context)
  if action is python_exec:
      result = kernel.exec(action.code)   # kernel state persists
      append(context, result)
  elif action is spawn_sub_agent:
      result = spawn_sub_agent(action.task)
      append(context, result)
  elif action is context_compact:
      context = summarize(context) + kernel.snapshot()
  elif action is answer:
      return action.answer
```

Key implementation requirement: **tool-outputs must be isolated** so that content from a tool cannot be interpreted as a model control token. See [renderer-isolation](../safety/renderer-isolation.md).

## Why it matters

- **Composability.** Python-as-tool-glue means the agent can combine tools arbitrarily without a schema registry negotiation.
- **Long-horizon state.** Persistent kernel + context compaction decouples "what the model attends to" from "what the task's state is."
- **Recursion.** Sub-agent delegation lets a planner model farm out work without fitting all subcontext in the window.
- **Co-training required.** External-harness bolt-ons underperform native training in INTELLECT-4's cross-harness evaluation. The paradigm matters most when the model is *trained* to use these primitives, not retrofitted.

## Gotchas & tricks

- **Sandboxing.** `python_exec` is arbitrary code — microVM isolation (Prime Sandboxes) is required in practice.
- **Context compaction is lossy.** A bad compaction ends the task; INTELLECT-4 penalizes failed compaction with reward −1 during RL.
- **Recursion budget.** Unlimited sub-agent spawns cause exponential cost; harness-level limits are load-bearing.
- **Prompt-injection surface.** Tool outputs inside the kernel can smuggle tokens; mitigation is the renderer (structural tokens emitted only by the harness, not by tool outputs).

## Sources

- Paper: *INTELLECT-4* — Prime Intellect Team — 2026 — [arXiv:2612.35428](https://arxiv.org/abs/2612.35428)
