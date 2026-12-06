# Grounded Policy Learning (GPL)
*Depth — preference-RL for computer-use agents that rewards actions consistent with the current screenshot, fixing imitation-learning's instruction-leakage failure mode.*

**TL;DR:** Computer-use agents trained by imitation on human demonstrations learn to predict the next action from the *instruction + prior actions alone*, often ignoring the actual screenshot. GPL diagnoses this and fixes it with counterfactual preference pairs: alter one statement in the screen description or one interface element in the screenshot, then train the agent to prefer the screen-faithful version. With 1K AgentNet demonstrations it raises **OSWorld-Verified success from 37.6% → 48.0%** for Qwen3.5-9B and **63.6% → 68.3%** for UI-Venus-2-9B, and raises Qwen3.5-9B's screen-sensitivity index from 54.7 → 63.0.

**Prereqs:** [dpo](../post-training/dpo.md), [rlvr](../post-training/rlvr.md)
**Related:** [grpo](../post-training/grpo.md), [screenspot-efficiency](../evaluation/screenspot-efficiency.md)

---

## What it is

A post-training step for computer-use agents that targets a specific failure mode: when the current screenshot is edited but the instruction and action history stay the same, a well-trained agent should change its action. An imitation-trained agent often does not.

## How it works

Counterfactual pair construction:

```
for (screenshot S, instruction I, trajectory H, correct action a):
    S' = edit_one_ui_element(S)        # or
    D' = edit_one_statement(describe(S))
    # (S', I, H) now has a different correct action a'
    pair = { chosen: (S,  I, H, a),  rejected: (S, I, H, a') }
    # the agent must prefer a given the ORIGINAL screenshot,
    # breaking shortcut reliance on (I, H) alone
```

Pairs are fed into a DPO-style preference loss. The reward is screen-faithfulness, not task success; a verifier-RL signal (success on OSWorld traces) is layered on top.

**CUASense**, the companion benchmark, measures a **screen sensitivity index**: how much the agent's action changes when only the screenshot is edited. Rises alongside task-success numbers under GPL.

## Why it matters

- Diagnoses a concrete, measurable failure of imitation-trained computer-use agents (instruction leakage).
- Requires only 1K demonstrations and a counterfactual generator; no large RL rollouts, no extensive reward modelling.
- Delivers a 10-point absolute OSWorld-Verified jump on Qwen3.5-9B — the kind of lift that normally requires orders of magnitude more compute.

## Gotchas & tricks

- The counterfactual generator has to produce plausible edits — a nonsensical edit creates a pair the model can distinguish trivially and the shortcut remains.
- Screen sensitivity is a *necessary* but not sufficient condition for grounding; a model can be sensitive and still wrong, so CUASense and OSWorld should be read together.
- The method is specific to vision-conditioned agents where the screen is the main grounding signal; tool-only agents would need a different counterfactual.
- GPL does not replace imitation learning, it follows it — the preference step corrects a specific residual bias.

## Sources

- Paper: *Grounded Policy Learning for Computer Use Agents* — Jeon, Baek, Shin et al., Seoul National University — arXiv 2612.04357.
