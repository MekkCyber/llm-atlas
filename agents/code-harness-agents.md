# Code-harness agents — VLMs in a persistent Python workspace

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Give a VLM agent a **persistent Python workspace** at both training and test time. The agent emits code that runs in-process, so **the exact same harness answers both offline visual-QA questions and live embodied tasks** — turning expensive simulator RL into cheap offline visual-QA RL. Introduced by **EviPilot** (2026). Transfers from offline training to VIGIL and EmbodiedBench **without any simulator rollout during post-training**.

**Prereqs:** [rlvr](../post-training/rlvr.md), [grpo](../post-training/grpo.md)
**Related:** [zero-shot-active-perception](zero-shot-active-perception.md), [grounded-policy-learning](grounded-policy-learning.md)

---

## What it is

Embodied-agent RL is painful: rollouts in a physics simulator are slow (~1s / step), bursty, and brittle across simulators. Meanwhile, visual-QA datasets are abundant, cheap, and offline.

The code-harness pattern collapses the distinction. The agent is a VLM that always acts by **emitting Python code** into a persistent workspace, where tool calls (image crop, OCR, retrieval, inventory manipulation, simulator step) are just function calls. During training, "the environment" is a visual-QA harness returning tool outputs for fixed inputs. During deployment, "the environment" is the real simulator — but the agent's harness interface is identical.

## How it works

### Harness contract

The agent sees only one API: **a Python REPL with a fixed library of tools**:

```
observe()         -> image
describe(image)   -> structured description
crop(image, box)  -> image
ocr(image)        -> text
act(command)      -> reward-free observation (sim only)
answer(x)         -> final task output
```

Tool outputs are **observable state** and go back into the REPL, not into a separate action channel. The agent's trajectory is a program being incrementally extended.

### Training pipeline (EviPilot specifics)

1. **SFT.** Train the VLM to emit well-formed code-based visual-QA trajectories on a fixed offline dataset. Standard next-token loss.
2. **RL on fixed-input visual QA.** Run GRPO (see [grpo](../post-training/grpo.md)) with K rollouts per visual-QA prompt. Reward = whether the final `answer()` matches ground truth. **No simulator calls** — all rollouts are code running against the same precomputed observation set.
3. **Zero-shot transfer** to VIGIL and EmbodiedBench. At deployment, the harness now includes a live `act()` tool; the agent uses it or not.
4. **Optional on-task RL.** Additional GRPO on VIGIL tasks with real `act()` for further gains.

### Why it transfers

Because the training harness is literally the deployment harness minus the live `act()` tool, the policy's input distribution and action-space encoding do not shift between phases. Everything the model learned about "what Python code to emit given a tool-rich context" applies verbatim.

## Why it matters

- **Kills the expensive step of embodied RL** (simulator rollouts) for the majority of training.
- **Data problem, not infra problem.** Scaling the agent is scaling visual-QA datasets, which the community already knows how to do.
- **Interpretable trajectories.** The agent's actions are human-readable Python — easier to debug, monitor for safety, or convert into tool-use traces for downstream audits.
- **Beats a base model under the same harness** on VIGIL and EmbodiedBench; on-task RL stacks on top for further gains.

## Gotchas & tricks

- **Tool library must be stable across train and test.** Even small renames or signature changes break the transfer story.
- **Persistent state is both a feature and a hazard.** The REPL accumulates variables across steps — useful for chaining tool outputs, dangerous when stale state leaks into later decisions. EviPilot's RL implicitly trains the policy to manage its own state; a bare VLM without this training often fails.
- **Reward signal must reach the code's end.** Credit assignment is coarse (final answer only). Long trajectories benefit from intermediate rewards (compile success, tool-call count) — currently open.
- **Not a replacement for live-env RL where interaction matters.** Tasks that require closing a control loop (dexterous manipulation, fine pursuit) still need real rollouts; code-harness RL handles the perception + planning stack, not the low-level controller.
- **Code-based action spaces enable composition.** Because the agent emits full Python, it can define helper functions mid-trajectory, retry with exponential backoff, etc. — behaviors a structured JSON action space can't express.

## Sources

- Paper: *From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training* — anon et al. (EviPilot), 2026 — [arXiv:2612.05163](https://arxiv.org/abs/2612.05163).
- Related: ReAct, Code-as-Policies — early formulations of code-emitting agents without the shared-harness training story.
- Benchmarks: VIGIL, EmbodiedBench.
