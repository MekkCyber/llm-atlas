# AutoCV-Bench
*Depth — 46 computer-vision engineering problems evaluated under independent-agent and planner-only settings.*

**TL;DR:** A benchmark that asks frontier models to *build* CV systems: 46 tasks spanning hidden distribution shifts, noisy labels, and multi-model pipelines. Each task is run twice — once with the model as an independent agent that writes and executes code end-to-end, and once with the model as a planner directing a fixed coding agent. Frontier models match human expert references on average; rankings shift substantially between the two settings.

**Prereqs:** *(none)*
**Related:** [../agents/README.md](../agents/README.md) · [../multimodal/README.md](../multimodal/README.md) · [livecodebench.md](livecodebench.md)

---

## What it is

An agent-as-ML-engineer benchmark for computer vision, introduced by Rasheed, Kurpath, Abouelhadid et al. (MBZUAI + academic collaborators, 2026).

- **Tasks.** 46 CV engineering problems. Each presents a dataset and a target metric; the agent must produce a working system.
- **Difficulty vectors.** Hidden distribution shifts between train and test, noisy labels, multi-model pipelines (detector → classifier → OCR), and task-specific preprocessing quirks.
- **Dual roles.**
  - **End-to-end.** The model writes, debugs, and runs code itself.
  - **Planner.** The model produces a plan; a fixed coding agent executes.
- **Human references.** Expert CV engineer baselines per task.

## How it works as an LLM/agent eval

- **Input.** Dataset description, target metric, allowed compute budget. The agent has standard ML tooling (Python, PyTorch, inspection utilities, GPU minutes).
- **Output.** A working system that produces predictions; the agent's own code is scored on correctness and on the metric.
- **Grading.** Automated metric on a held-out split, plus human review for tie-breaking on multi-model pipelines.
- **Two headlines.** End-to-end average vs planner-only average. The gap is informative: a model better at planning than code writing will do better in the planner setting; a model that benefits from vision inspection will do better end-to-end.

## Why it matters

- **Isolates planning from execution.** Prior "agent writes ML code" benchmarks confound the two.
- **Vision-grounded.** The agent's own visual perception is in the loop — it looks at its training data, inspects failures, and iterates. Frontier models reportedly do this competently, which is itself a measured capability.
- **Named failure modes.** Hidden distribution shifts, label noise, multi-model composition — explicit categories that tell teams where models break.
- **46 tasks is enough to discriminate.** Variance per-task is non-trivial but aggregate numbers remain meaningful.

## Gotchas & tricks

- **Compute budget is a confound.** Agents given more GPU minutes do better even if their algorithm is worse; always report budgets.
- **Planner setting depends on the fixed coding agent.** Different base coding agents produce different absolute numbers in the planner track; relative ranking is more stable than absolute.
- **Human references are not uniformly expert.** Different tasks drew on different annotators; compare cross-model, not across human reference lines.
- **Multi-model pipeline scoring is sensitive to interface decisions.** Report pipeline structure alongside final metrics so that failures can be attributed to the right component.

## Sources

- Paper: *AutoCV-Bench: Can Frontier Models Autonomously Solve Computer Vision Problems?* — Rasheed, Kurpath, Abouelhadid, Deria, Abuhani, Hany, Muhammad, Maani, Zama, Ren, Shah, Yang, Cholakkal, Khan, Khan, MBZUAI + academic collaborators, 2026, [arXiv 2612.29408](https://arxiv.org/abs/2612.29408). 46 tasks, two settings, frontier-vs-human-expert comparison.
