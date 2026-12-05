# Grounded Policy Learning (GPL) for computer-use agents

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Computer-use agents trained by imitation learn to predict the "next plausible action for the task" without actually reading the screen — because human demonstrations don't require the model to. **GPL** builds **counterfactual state pairs** by editing text or image in the current screen so it conflicts with the task, then trains the agent to prefer the screen-consistent action over the task-consistent-but-screen-wrong one. Needs **no environment interaction and no extra labels**. With 1K trajectories, lifts OSWorld-Verified success by 7–11 points.

**Prereqs:** [dpo](../post-training/dpo.md), [rlvr](../post-training/rlvr.md)
**Related:** [cot-monitoring](../safety/cot-monitoring.md)

---

## What it is

Imitation-trained CUAs (Qwen3.5-9B, UI-Venus-2-9B) succeed on tasks where the next action is predictable from the task prompt alone: "open Firefox and go to google.com" → always same clicks. On tasks where the correct action depends on the *current* screen state (a dialog that popped up, a scrollbar position, a changed URL), these agents fail — they emit a plausible-looking click that is wrong for the screen.

GPL is a **post-hoc, offline, label-free** training step that removes this shortcut by forcing the model to attend to the screen.

## How it works

For each existing trajectory step $(s_t, a_t, \text{task})$ in AgentNet (or any demo dataset):

1. **Build a counterfactual state** $s_t'$ by *editing $s_t$* so the correct action under $s_t'$ is different from $a_t$. Two edit types:
   - **Text edit:** change a visible label, URL, or dialog text.
   - **Image edit:** mask, move, or replace a UI element.
2. **Construct a preference pair** $(s_t, a_t) \succ (s_t', a_t)$: the demonstrated action is correct on the original screen but *wrong* on the counterfactual screen.
3. **Train with a DPO-style loss** over these pairs: the agent is updated to prefer $a_t$ on $s_t$ and *not* prefer $a_t$ on $s_t'$. In effect, this forces the policy's logit for $a_t$ to depend on the screen.

No environment, no simulator, no reward model, no human labels beyond what's already in the demo.

```
for (s_t, a_t, task) in trajectories:
    s_t_cf = edit(s_t)                     # text or image perturbation
    L_DPO = -log σ(β * [log π(a_t|s_t,task) - log π(a_t|s_t_cf,task)] - margin)
    update(policy, L_DPO)
```

## Why it matters

- **A cheap offline step cures a core failure mode of CUAs.** Hallucinated clicks on "task-plausible but screen-wrong" actions are the #1 source of CUA errors in the wild.
- **Label-free and simulator-free.** The counterfactual states are auto-generated from existing trajectories. No new OSWorld rollouts, no human annotation.
- **Scales to any CUA.** Works with any policy that outputs action distributions over demonstrated actions — tested on Qwen3.5-9B and UI-Venus-2-9B.
- **Benchmarks.** With only 1K AgentNet trajectories: Qwen3.5-9B OSWorld-Verified **37.6 → 48.0**; UI-Venus-2-9B **63.6 → 68.3**. Also improves screen-sensitivity on the authors' **CUASense** benchmark.

## Gotchas & tricks

- **Edit quality matters.** If the counterfactual state is "unrealistic" (nonsense text, broken image), the model learns to ignore it as noise rather than attend to the real content. Edits should be plausible-looking.
- **Over-regularization risk.** Too many counterfactual pairs pushes the policy to be screen-sensitive even when the task context should dominate (e.g. generic warm-up clicks). Mixing GPL updates with standard SFT updates keeps the behavior balanced.
- **Text edits are easier to automate than image edits.** OCR + swap on the DOM gives clean text counterfactuals; image counterfactuals require a diffusion-based editor and QA.
- **GPL vs. RL post-training.** GPL is strictly weaker in theory than live-environment RL, but much cheaper and sufficient for the hallucinated-click failure mode specifically.
- **Agent must observe the screen in the right modality.** GPL only helps if the screen is actually passed to the model as input every step — not just at task start.

## Sources

- Paper: *Grounded Policy Learning for Computer Use Agents* — Byungwoo Jeon, Jinheon Baek, Jinwoo Shin (SNU + KAIST), 2026 — [arXiv:2612.04357](https://arxiv.org/abs/2612.04357).
- Background: *Direct Preference Optimization* — Rafailov et al., 2023 — the DPO loss GPL reuses on counterfactual pairs.
- Related: OSWorld benchmark (Xie et al., 2024).
