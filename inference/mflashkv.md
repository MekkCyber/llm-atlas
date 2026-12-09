# MFlashKV
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** SSD-backed runtime KV cache for million-token-context serving, introduced in MiniMax-M4. The KV cache for pre-selected blocks is kept in HBM; the rest is **paged to SSDs in 4 KiB units** and **prefetched asynchronously** by the block selector so the decode path never waits on transfers. Combined with MSA2 sparse attention (which only reads 2,048 tokens per query), this lets a model with 1M-token context serve on Ascend 950DT hardware with 0.5× the HBM capacity of a GB300 while matching GB300 serving throughput.

**Prereqs:** [attention.md](../fundamentals/attention.md), [mla.md](../architectures/mla.md)
**Related:** [msa2.md](../architectures/msa2.md)

---

## What it is

Even with sparse attention, a 1M-token context produces more KV data per layer than HBM can hold on most accelerators — especially non-NVIDIA chips like the Ascend 950DT. Standard KV-cache compression (MLA, GQA, KVzip) shrinks the per-token footprint; MFlashKV instead keeps the **full** cache but moves most of it off HBM to SSDs, relying on a block-level selector to prefetch only what the current query will read.

## How it works

- **4 KiB paging.** The KV cache is divided into 4 KiB pages. Each page holds a block of tokens' keys/values at a given layer.
- **HBM working set.** Only pages that the next decode step will read live in HBM. Pages recently used but no longer selected can be evicted to SSD.
- **Asynchronous prefetch.** MSA2's two-layer lookahead gives MFlashKV two layers of notice about which blocks will be read. The scheduler fetches those pages from SSD on an async stream so the decode path reads from HBM as usual.
- **SSD ↔ HBM bandwidth budget.** Serving on Ascend 950DT uses local SSD per chip with enough sequential bandwidth to keep the working set fresh; the paper reports no main-path waits on transfers in the serving configuration.
- **Integration with MSA2.** MFlashKV is designed around MSA2's block-level selection. Prefetch granularity matches MSA2's 16-token blocks aligned to page boundaries.

## Why it matters

- **1M-token serving at HBM-limited accelerators.** The Ascend 950DT has half the HBM of a GB300; MFlashKV + MSA2 close the serving-throughput gap (1,589 tokens/s per chip at 100 tokens/s per user, matched to GB300 peers).
- **Decouples context length from HBM.** With MFlashKV, context length scales with available SSD, not HBM. Multi-TB SSD is cheap compared to HBM upgrades.
- **Composes with KV-cache compression.** MFlashKV offloads; MLA / CalKV / KVzip shrink what gets offloaded. The orthogonality is real — a future design could stack both.
- **Shifts the long-context memory story.** For most of 2024–2026, long-context memory was about shrinking what's in HBM. MFlashKV demonstrates the alternative: keep it all, page what you don't need.

## Gotchas & tricks

- **SSD wear.** Continuous writes to local SSDs over long serving sessions matter. Production deployments need eviction policies that don't hot-write a small set of pages.
- **Prefetch misses hurt latency.** If the MSA2 selector picks a block whose page isn't yet in HBM, the decode step stalls on the SSD read. The two-layer lookahead gives some slack; aggressive selector changes consume it.
- **Not useful for short context.** At context lengths where the full KV fits in HBM, MFlashKV adds overhead without benefit. Trigger it only when sequence length exceeds a configured threshold.
- **Depends on block-structured attention.** A model without MSA2-style block selection can't cheaply know which pages to prefetch. MFlashKV and MSA2 are co-designed; splitting them loses most of the win.
- **Page size (4 KiB) is tuned to SSD characteristics.** Smaller pages increase indexing overhead; larger pages waste HBM on unused tokens within a page. 4 KiB is the authors' sweet spot.

## Sources

- Paper: *MiniMax-M4: Scaling Model Intelligence Under Compute Constraints* — MiniMax, 2026 — [arXiv:2612.11484](https://arxiv.org/abs/2612.11484) — introduces MFlashKV.
- Related: MSA2 (same paper) for the block-selection mechanism MFlashKV prefetches against.
