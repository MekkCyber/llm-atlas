# Belief-State Memory (B-MEM)
*Depth — explicit natural-language belief state as a compatibility filter over retrieved skills.*

**TL;DR:** B-MEM gives an LLM agent an explicit, natural-language "belief state" that tracks what it currently thinks is true about the environment and task progress. When the agent retrieves a skill from its procedural memory, the belief state acts as a filter — the agent uses it to decide if the skill applies and to rewrite its relevant parts into actionable guidance. Boosts success on ALFWorld/WebShop both as an inference framework and as an RL training signal.

**Prereqs:** [tool-calling](../agents/README.md)
**Related:** [harness-evolution](harness-evolution.md)

---

## What it is

A memory architecture for LLM agents with two components:

- **Procedural memory** — a bank of skills (short natural-language how-tos, plus optional code snippets) retrieved by similarity.
- **Belief state** — a running, free-text summary of the environment and task progress, updated every few steps.

Standard retrieval-augmented agents inject retrieved skills directly into context. B-MEM instead passes each retrieved skill through a *belief-conditioned rewrite*: the model is asked, given the belief, to decide whether the skill is relevant and, if so, extract only the parts of the skill that apply to the current state.

## How it works

At each agent step:

1. Update the belief state from the last observation (an LLM call: "update the belief given $o_t$").
2. Retrieve top-$k$ skills from procedural memory keyed on the current task + belief.
3. For each retrieved skill $s$, call the model: *"Given belief $b$, is $s$ relevant? If yes, extract the parts that apply."* Keep only the relevant sliced skills.
4. Compose a reduced prompt and act.
5. After the step, optionally add the (state, action, outcome) triple back to procedural memory.

For RL training, the belief state is included in the observation space so the policy conditions on it directly; the compatibility-filtered skills form a dense auxiliary signal.

## Why it matters

Pure RAG injects whatever the retriever ranks highly, even if the skill is for a different state. Pure planning is expensive. The belief state is a cheap *symbolic bridge*: it's a text summary, so any LLM can read it, but it carries enough structure for a compatibility filter to meaningfully reject irrelevant skills.

Reported results:

- Inference: highest success on ALFWorld and WebShop as a plain inference framework (no RL).
- RL: 98.8% on ALFWorld, 90.3 on WebShop when used as the RL training signal.
- Also helps a production CLI agent on SkillsBench — the belief-filtered context is smaller *and* more effective.

## Gotchas & tricks

- **Belief drift.** The belief state is maintained by the model itself; it can drift from reality if the environment is noisy. Recompute from the last $k$ observations, not just incrementally.
- **Compatibility filter is a token cost.** One extra LLM call per retrieved skill per step. Batch it, or run a cheaper lightweight model for the filter.
- **Belief format matters.** Structured bullets ("- have: hammer\n- door: locked") outperform free-text summaries in ablations. Prompt for structure.
- **Skills must be modular.** A skill written as a monolithic "do X then Y then Z" won't slice cleanly. Store skills as bulleted preconditions + actions.
- **RL side: credit assignment.** When the belief is wrong, action rewards can be misattributed. Include belief-correctness proxies in the reward or the agent may learn self-reinforcing bad beliefs.

## Sources

- Paper: *B-MEM: Belief-Grounded Procedural Knowledge Use for LLM Agents* — Kim et al., Seoul National University, 2026 — arXiv:2612.16400.
- Prior art: Voyager (skill libraries), ReAct (interleaved reasoning/acting), Reflexion (self-reflection memory).
