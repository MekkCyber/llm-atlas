# Zero-shot active perception with frozen VLMs

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A **frozen** pretrained VLM can act as its own active-perception policy — deciding what to look at next, predicting what a candidate action will reveal, and judging whether the resulting observation is sufficient — **without any training**. The agent answers three recurring prompts per decision step: *what evidence do I need*, *what will this action reveal*, *did the new view show it*. Matches or beats five trained exploration baselines on ESI-Bench while using fewer actions.

**Prereqs:** [attention](../fundamentals/attention.md)
**Related:** [cot-monitoring](../safety/cot-monitoring.md), [grounded-policy-learning](grounded-policy-learning.md)

---

## What it is

Active perception — choosing *what to look at next* given a question and partial observations — is usually framed as RL: train a policy to maximize answer accuracy on exploration-constrained tasks. The policy is a separate model from the VLM that answers the final question.

This paper argues the policy isn't needed. A capable **frozen VLM** can do active perception **as a prompting pattern**, with no weight updates.

## How it works

At each decision step the agent asks the frozen VLM three typed questions, each a single forward pass:

### 1. What evidence do I need?

Given the task and current observations, the VLM lists what it doesn't yet know. Output is a structured list of **missing-evidence items** (e.g. "the back of the box", "the stove-knob label").

### 2. What will action $a$ reveal?

For each candidate action (move, zoom, rotate, interact), the VLM predicts the content it expects to see after the action. Compact text or a tag set, not pixels.

### 3. Did the resulting observation show what I needed?

After executing the top-ranked action and getting a new frame, the VLM is asked whether the missing evidence is now present. If yes, exit the exploration loop and answer the task; if no, update the evidence list and iterate.

```
loop:
    missing = VLM.ask("What evidence is missing?")
    scores  = [VLM.ask("Will action a reveal missing?") for a in candidates]
    obs'    = env.step(argmax(scores))
    done    = VLM.ask("Is missing evidence now visible?", obs')
    if done: break
return VLM.answer(task, obs')
```

**No gradient updates** anywhere. All three prompts operate on the same frozen VLM used for the final answer.

## Why it matters

- **Eliminates a trained exploration policy.** A substantial subfield of active-perception papers trains separate RL policies; this paper shows that for current frontier VLMs the extra training buys little.
- **Zero-shot generalization to new tasks and scenes.** No per-task training; the prompting pattern is the whole system.
- **Benchmarks.** On **17 tasks, 2,420 ESI-Bench questions**, Qwen3.8-27B and Muse Glimmer-30B approach oracle-view accuracy. Qwen beats the strongest of five trained exploration baselines on held-out scenes while using **fewer actions**, including on a physical mobile manipulator.
- **Strong baseline for the field.** Future active-perception papers must now show gains over this zero-shot recipe to count as progress.

## Gotchas & tricks

- **VLM must be capable.** The paper reports results on Qwen3.8-27B and Muse Glimmer-30B scale; smaller VLMs don't follow the prompting pattern reliably.
- **Candidate actions must be enumerable.** The scoring step picks among candidates; for continuous action spaces, quantize first.
- **Loop-count cap.** Without a maximum step cap, a mis-specified "missing evidence" list can drive infinite exploration. Set a hard budget (the paper uses a modest cap).
- **Not fine-tuning competitive on narrow tasks.** For a specific repeated task with abundant training data, a dedicated policy still wins. The zero-shot recipe wins on **held-out tasks** and on breadth.
- **Latency.** Three VLM forward passes per decision step is acceptable for lab benchmarks but may be slow for high-frequency real-time control; batch the three prompts into one when possible.

## Sources

- Paper: *Rethinking Active Perception with Passive VLMs* — Sangoh Lee, Sangwoo Mo, Wook-Shin Han (POSTECH), 2026 — [arXiv:2612.03306](https://arxiv.org/abs/2612.03306).
- Benchmark: ESI-Bench — 17 tasks, 2,420 questions, released with the paper.
