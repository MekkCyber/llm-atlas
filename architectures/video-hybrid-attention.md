# Video Hybrid Attention (VHA)

*Depth — hybrid attention variant for autoregressive video generation that replaces full softmax layers with overlapping local windows plus joint multi-frame memory.*

**TL;DR:** Autoregressive video generation is bottlenecked by the growing KV cache across frames. Hybrid attention replaces some full-softmax layers with cheaper local or memory-based attention, but prior recipes lose quality under aggressive budgets. VHA uses **overlapping local softmax windows** (smooth across frame boundaries) and **joint multi-frame memory updates** (amortized writes), and chooses which layers to replace via **Discrete Layer Selection (DLS)** under an exact budget. Preserves teacher quality at 50% replacement and gives 2.14× speedup / 51.7% peak memory reduction at 75% budget for 921-frame videos.

**Prereqs:** [multi-head-attention.md](multi-head-attention.md), [_moe.md](_moe.md) (adjacent sparse-compute pattern)
**Related:** [mla.md](mla.md), [capacity-factor.md](capacity-factor.md)

---

## What it is

Full softmax attention over a long video sequence costs $O(N^2)$ in the KV cache. A hybrid architecture keeps softmax at some layers (quality-preserving) and swaps others for cheaper variants — linear attention, Mamba-style SSM, local windows. The design question is **which** layers to replace and **how** to replace them so the model still matches the full-attention teacher.

Prior hybrid recipes pick layers greedily, use non-overlapping windows that produce boundary artifacts across frames, and update memory per-token. All three choices lose quality under aggressive replacement budgets.

## How it works

Three coupled pieces:

### 1. Overlapping local softmax windows

For a replaced layer, attention computes softmax over a window of recent tokens that **overlaps** with neighboring windows at frame boundaries (e.g., stride half the window size). Overlap smooths inter-frame continuity that non-overlapping windows break; the extra compute is modest because windows are small.

### 2. Joint multi-frame memory

Memory-bank attention (for retaining long-range context) is updated **jointly across multiple consecutive frames** rather than per-token or per-frame. One write per $k$ frames amortizes the memory-write cost and reduces fragmentation of the cache.

### 3. Discrete Layer Selection (DLS)

Rather than greedy layer replacement, DLS casts "which $m$ of $L$ layers to replace under an exact budget" as a discrete optimization solved offline with a learned proxy of per-layer sensitivity. Runs ~4.19× faster than the greedy baseline because the sensitivity proxy avoids per-candidate re-evaluation.

Training is **three-stage distillation** from the full-softmax teacher: (1) freeze backbone, train replaced layers only; (2) joint fine-tune; (3) sharpening pass with teacher-forcing.

## Why it matters

- **Pushes the hybrid-attention Pareto frontier.** More layers can be safely replaced before quality degrades.
- **Memory-reduction is compound with speed-up** — important for long-video deployment where peak memory is the hard limit, not throughput.
- **Reported numbers.** Teacher quality at 50% replacement on VBench Short and Long. At nominal 75% budget: 2.14× speedup, 51.7% peak memory reduction at 921 frames. DLS itself runs 4.19× faster than greedy.
- **Transferable patterns.** Overlapping windows and joint memory updates are general enough to apply to AR audio/video stacks beyond the paper's specific setup.

## Gotchas & tricks

- **Window stride is a tunable.** Too small gives redundant compute; too large and frame boundaries reappear as artifacts.
- **Memory update period $k$** is per-model: higher $k$ for longer videos, lower for short.
- **DLS budget is exact, not a target.** The solver finds the best $m$-layer replacement at that budget; sweep budgets rather than hoping one value is optimal.
- **Distillation stages are not interchangeable.** Skipping stage 1 (frozen-backbone warmup) empirically hurts stability at high replacement ratios.
- **Not for text-only LLMs.** The frame-boundary geometry is the whole point of overlapping windows; ordinary language modeling doesn't need it.

## Sources

- Paper: *Improving Hybrid Attention for Efficient Autoregressive Video Generation* — Zhang, Lan, Chen, Wang, Wu, Cheng, Zhang, Hong, Li, Yang — 2026 — [arXiv:2612.13428](https://arxiv.org/abs/2612.13428).
