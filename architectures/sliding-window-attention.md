# Sliding-Window Attention (SWA)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Each query attends only to the previous $W$ tokens instead of the full history. Reduces attention compute from $O(T^2)$ to $O(TW)$ and caps the per-layer KV cache at $W$ tokens. Used as a *local* attention branch in hybrid models (Mistral, Gemma 2, Griffin, Jamba) and, more recently, as the **K/V-pair construction stage** inside Delta-Rule linear-attention networks (SWGDN).

**Prereqs:** [multi-head-attention.md](./multi-head-attention.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [_linear-attention.md](./_linear-attention.md) · [born-attention.md](./born-attention.md) · [mla.md](./mla.md)

---

## What it is

Standard causal attention lets position $t$ attend to all positions $s \le t$. SWA restricts the set to $\{s : t-W < s \le t\}$ for a window size $W$ (typical: 128 to 4096). The mask stays triangular, just **banded**.

Two deployment modes:
- **As the sole attention mechanism**: enough on its own only if the model has some other way to pass information across the window (e.g. stacking layers, so effective receptive field grows as $L \cdot W$).
- **As a local branch in a hybrid**: paired with a global mechanism — full attention every $N$ layers (Mistral), state-space layer (Griffin / Mamba-2), or linear attention branch (Jamba).

## How it works

The per-head computation:
$$ y_t = \text{softmax}\big(q_t K_{[t-W+1, t]}^\top / \sqrt{d}\big) \, V_{[t-W+1, t]} $$

Implementations:
- **Dense masked form**: same cost as full attention, mask zeroes the out-of-window entries. Easy, wasteful.
- **Banded kernel** (Mistral, FlashAttention sliding window): skips masked blocks; $O(TW)$ FLOPs.
- **Chunked**: process in chunks of size $W$ with a "ghost" overlap, letting each chunk see its predecessor.

For **Delta-Rule linear attention** (SWGDN), SWA is not the output operator — it's the stage that *builds the K/V pairs feeding the recurrent state update*. Instead of projecting $K, V$ from a 1-D short convolution over $x$, you run a short SWA and use its output as $K, V$. This makes consecutive K/V pairs *more similar*, stabilizing the online-learned regression that the recurrent state represents.

## Why it matters

- **Memory**: caps KV cache at $W$, unlocking long context on fixed hardware.
- **Compute**: $O(TW)$ vs $O(T^2)$ — hugely cheaper at training time with FlashAttention sliding-window support.
- **Hybrid enabler**: SWA is the cheapest "local" branch to pair with a global mechanism; nearly every modern hybrid architecture uses it as the local component.
- **As K/V construction**: in SWGDN, replacing 1-D convs with SWA gives free quality gains on top of GDN2 and KDA at 340M scale, without changing the state-update or chunk-wise parallel math.

## Gotchas & tricks

- **Window too small = no copy**: if $W <$ typical needle-in-haystack distance for the task, SWA-only models fail completely. Hybrids avoid this.
- **Receptive field grows with depth** — so you can shrink $W$ if you have many layers.
- **RoPE and SWA**: RoPE's periodic frequencies interact subtly with hard window boundaries; most implementations apply RoPE first, then band the mask.
- **In SWGDN**: the SWA is small (window ~32–128), used only as a feature extractor — not the main compute path. Keeps the chunk-wise parallel algorithm intact.
- **Chunked attention ≠ SWA**: chunked (block-sparse) is non-overlapping blocks, SWA is a sliding band. Both work but have different edge behavior.

## Sources

- Beltagy et al. — *Longformer: The Long-Document Transformer* (2020).
- Jiang et al. — *Mistral 7B* — [arXiv:2310.06825](https://arxiv.org/abs/2310.06825) (SWA as a core attention mode).
- Gemma 2, Griffin, Jamba technical reports — SWA as the local branch in hybrids.
- *SWGDN: Improving Gated Delta Networks with Sliding-Window Attention* — 2026 — [arXiv:2611.33257](https://arxiv.org/abs/2611.33257) — SWA as K/V construction.
