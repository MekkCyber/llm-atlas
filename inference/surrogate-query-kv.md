# Surrogate-Query KV Cache Compression (ReSQue)
*Depth — compress the KV cache against the *expected* future attention, approximated by learned per-head query vectors.*

**TL;DR:** Streaming video assistants have to evict KV tokens before they know what the user will ask next. Current-query-based scoring (H2O, SnapKV, attention sinks) doesn't apply — there's no query at write time. ReSQue defines the ideal per-token score as *the attention a token would receive, averaged over all possible future questions*, and approximates it with a small set of learned **surrogate query vectors** per attention head. These queries are trained once (from calibration videos paired with questions), then score the cache at runtime with no extra passes. Best or tied best on 25 of 27 long-video settings across three VLMs.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../architectures/mla.md](../architectures/mla.md), [../architectures/multi-head-attention.md](../architectures/multi-head-attention.md), [../multimodal/README.md](../multimodal/README.md)

---

## What it is

A KV-cache scoring rule for the **streaming-unknown-query** setting. Per attention head, a small bank of trained query vectors replaces the current query when computing attention-based retention scores. Tokens with low scores against this bank are evicted.

The surrogate vectors approximate
$\bar s(k) = \mathbb{E}_{Q \sim p(Q)}\big[\text{softmax}(q^\top k)\big]$
— the attention a cached key $k$ would receive in expectation over the future question distribution $p(Q)$. The expectation is estimated from calibration (video, question) pairs, then distilled into the surrogate vectors.

## How it works

Training (offline):

```
collect calibration pairs (video_i, question_i)
for each pair:
    run VLM, record per-head attention scores on cached video tokens
distill per-head surrogate vectors q̃_1, ..., q̃_K to minimize
    || softmax(Q̃^T K_cached) - mean_i softmax(q_i^T K_cached) ||
```

Inference (streaming, per head):

```
for each cached video token k:
    score(k) = max_j softmax(q̃_j^T k)
evict tokens with lowest scores to fit cache budget
```

No teacher model at inference, no separate scorer network — the scoring is a matrix-vector product per head using the surrogate bank.

## Why it matters

Prior KV compression was built for the *question-first* setting: the user asks, the model prefills, the cache is scored against the current query. Streaming video flips this — the cache grows for minutes while questions arrive sporadically. Existing scorers simply don't apply.

ReSQue is the first clean formulation of the streaming compression problem as "approximate the expectation over future queries" and a working approximation of it. The approximation is cheap enough to deploy at streaming throughput (matrix-vector per head, no extra model passes), and it tracks real question-conditioned attention more closely than sliding-window or attention-sink baselines.

## Gotchas & tricks

- Calibration distribution matters: if your deployed question distribution differs sharply from the calibration set, surrogate quality degrades. Calibration is cheap enough to re-run per domain.
- Bank size $K$ is a hyperparameter — too small and you approximate the mean, too big and you waste compute. Authors find small $K$ (single digits per head) suffices.
- Per-head independence is the key assumption that keeps this scalable. Cross-head surrogate coupling could tighten accuracy at a cost not reported here.
- Pairs naturally with sliding-window baselines — surrogates score the long tail, sliding window protects the recent window.

## Sources

- Paper: ReSQue: Representative Surrogate Query for Streaming Video KV Cache Compression — Youn, Park, Kim, Lee, Lee, Sung — arXiv:2611.41446 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.41446)
