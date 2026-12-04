# Verified Visual Search (VERVE-Train)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A GRPO training recipe that fixes the "VLM hallucinates targets that are not there" failure mode of visual-search models. Introduces **negative queries** (minimally-edited images where the queried target has been removed) into the RL training distribution, and adds **on-policy self-verification rewards**. Trained Qwen3.5-9B beats Gemini-3.7-Flash by 13.8 points on paired accuracy while staying competitive on 8 perception benchmarks.

**Prereqs:** [../post-training/grpo.md](../post-training/grpo.md), [../post-training/_rewards.md](../post-training/_rewards.md)
**Related:** [_unified-multimodal-models.md](./_unified-multimodal-models.md) · [../post-training/rlvr.md](../post-training/rlvr.md)

---

## What it is

Modern visual-search VLMs (SearchForYou, Zoom-in VLMs, etc.) crop and reason over high-resolution images to find small objects. They substantially improve *recall* of the queried target — but their *abstention* behavior degrades: when the target is not present, they confidently invent it. VERVE calls this the **perception-hallucination trade-off**.

VERVE-Train is a GRPO-style post-training recipe that explicitly teaches the model to answer "no". It is complemented by two benchmarks (VERVE-MCQ, VERVE-Binary) that pair each positive query with a minimally-edited negative version, so the model must distinguish "present" from "absent" at the same visual detail.

## How it works

1. **Negative-query data generation.** For each positive (image, query, target) triple, construct a matched negative by minimally editing the image so the target no longer exists (inpainting / removal). Keep every other aspect identical, so the model cannot cheat on scene-level cues.

2. **Mixed GRPO rollouts.** During RL training, sample both positive and negative queries in each group. Reward:
   - **Correct abstention** on negative queries ← discrete reward for answering "not present".
   - **Correct identification** on positive queries ← standard match reward.
   - **Self-verification reward** (second mode): after the model answers, prompt it to verify its own answer on the same image; reward matches between its initial answer and the verification only when the initial answer was ground-truth-correct.

3. **Standard GRPO update** on the mixed reward, with the group baseline as usual.

Key design choice: the negative queries are *minimally* edited so that the model must learn to look, not learn a trivial distribution shift. The self-verification reward is an implicit way to train the model to **check its own perception** — a lightweight form of reasoning before answering.

## Why it matters

- Shifts the training signal for visual search from "can you find X?" to "do you know *whether* X exists?". Directly attacks the hallucination that makes current VLMs unsafe to deploy as perception modules.
- **Transferable**: VERVE-Train gains transfer to 7 external out-of-distribution benchmarks across tasks, domains, and modalities, suggesting the model learns generic grounded-abstention behavior rather than a benchmark trick.
- **Preserves perception**: 8 perception benchmarks stay within noise after VERVE-Train — the model gets more honest without getting blinder.

## Gotchas & tricks

- **Minimal edits are mandatory**: large edits (removing the entire object plus context) teach a distribution shift, not verification.
- **Imbalanced sampling**: too many negatives, the model learns to always abstain; too few, the hallucination persists. The paper's sweet spot sits near a 1:1 positive/negative mix.
- **Self-verification reward shape**: only reward *agreement with ground truth plus consistency*. Rewarding agreement alone collapses the model to trivial consistency (always "no").
- **GRPO baseline stability**: mixing positive and negative in the same group gives a natural variance-reducing baseline since both appear in every group.

## Sources

- Paper: *VERVE: Verified Visual Search* — 2026 — [arXiv:2612.00589](https://arxiv.org/abs/2612.00589).
