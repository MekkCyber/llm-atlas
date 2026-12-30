# LEND — ultra-long-context speculative decoding by borrowing the target's reader

*Depth — a drafter that reads 1M-token context through the target model's own attention heads.*

**TL;DR:** LEND (Learn Near, Borrow Far) is a speculative-decoding trick for ultra-long-context inference. The drafter sees only the latest ~4K tokens itself, but reads the *entire* context through **frozen copies of one attention-head group** of the target model — a "reader" group whose heads already attend almost exclusively to the sentence that holds the answer. The draft KV cache is a fixed size regardless of input length; drafter training uses only short sequences. Trained at ≤4K context, parallel drafters (DFlash, DSpark) built on LEND accept **3–5 tokens per step up to 1M context** and decode **3.1–3.4× faster** than the target alone.

**Prereqs:** [../architectures/multi-head-attention.md](../architectures/multi-head-attention.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../fundamentals/dca.md](../fundamentals/dca.md) · [../architectures/mla.md](../architectures/mla.md)

---

## What it is

A modification to the parallel-drafter family of speculative-decoding methods (DFlash, DSpark, EAGLE-style) that removes the drafter's need for long-context training or a long-context KV cache. The drafter's own layers process a short local window; wherever a long-range attention would normally be needed, LEND reuses a specific group of attention heads from the target as a frozen read-only module that queries the target's existing KV cache.

The trick exploits an observed property of long-context Transformers: a small subset of attention heads — the "reader" group — handles the entire long-range retrieval work. At 1M-token inputs on Qwen3.5-4B, this group attends mostly to the single sentence that contains the answer the model is about to write.

## How it works

1. **Identify the reader.** On a held-out set of long inputs, measure which attention heads most consistently attend to the ground-truth answer sentence. Pick one group (e.g., all heads in one specific layer) as the reader. Done once per target model.
2. **Freeze-and-share.** Create a frozen copy of the reader group's Q/K/O projections. The drafter can call this module without updating it.
3. **Train the drafter near.** Train parallel drafters (DFlash, DSpark) *unchanged* — only with ≤4K-token inputs. Drafter layers only ever process local tokens.
4. **Borrow far at inference.** When generating in long context:
   - Drafter attends to its local (short) window with its own weights.
   - Wherever long-range info is needed, the drafter queries the frozen reader group, which performs attention over the target model's existing KV cache.
   - Drafter KV cache stays fixed-size; no new long-context KV grows.
5. **Verify as usual.** Target model accepts/rejects proposed tokens in one forward pass, same as standard speculative decoding.

Because the drafter's own layers never see long context, the training recipe is unchanged — the one shared "reader" module is what extrapolates from 4K to 1M.

## Why it matters

Speculative decoding has been the workhorse for throughput gains in LLM serving, but has scaled poorly to long context: either the drafter has to be trained on long sequences (expensive) *and* keep a long-context KV cache (memory bomb), or it falls back to a short-window drafter and token acceptance drops off a cliff past training length.

LEND sidesteps both: training stays short, KV cache stays small, and acceptance stays high because the drafter has effectively perfect long-range retrieval via the target's own weights. Over 200× context extrapolation (4K → 1M) with no drafter retraining is the headline.

The reader observation (one head group does all the long-range work) also mirrors earlier findings on "attention sinks" and single-head retrievers, suggesting the pattern is general — LEND-style borrowing should transfer to EAGLE and other drafter families.

## Gotchas & tricks

- **The reader group has to exist.** The paper identifies a single group of heads in Qwen3.5-4B that is empirically responsible for long-range retrieval. Other models may have the function distributed across layers; without a clean group, LEND may need to borrow more and lose some of its efficiency.
- **Fixed-size draft KV cache is a feature, not a bug.** Because the drafter never looks at the long context directly, its memory footprint doesn't grow with input length. This matters at 1M context more than the speedup.
- **Compatible with parallel drafters, not sequential ones.** Empirical results are on DFlash and DSpark (parallel drafters). Sequential drafters (vanilla small-model speculation) would need a different integration point.
- **Reader selection is offline.** The reader-group identification pass is done once per target model on a calibration set, then frozen. No per-input head selection at serve time.

## Sources

- Paper: *LEND: Ultra-Long-Context Speculative Decoding Needs Only One Reader* — Lin et al., 2026 — [arXiv:2612.45079](https://arxiv.org/abs/2612.45079)
- Code: [github.com/TUDa-HWAI/LEND](https://github.com/TUDa-HWAI/LEND)
