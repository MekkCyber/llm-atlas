# Modality-Aware MoE (MMoE)
*Depth — explicit modality tag drives shared-expert selection, per-modality load-balancing bias, and optional memory-module activation in a multimodal MoE.*

**TL;DR:** In a multimodal MoE, tokens from different modalities (text, vision, audio) have different statistical profiles — different token counts per sample, different informativeness distributions, different attention needs. Homogeneous MoE routing has to learn modality implicitly. Modality-Aware MoE tags every token with a modality label and uses that label to (a) pick which **shared expert** is active, (b) decide which **load-balancing bias** applies, and (c) gate modality-specific memory modules. Shipped in Youtu-VL 2.0 (32B-total / 4B-active, 128 routed experts).

**Prereqs:** [_moe.md](_moe.md), [deepseek-moe.md](deepseek-moe.md), [aux-loss-free-balancing.md](aux-loss-free-balancing.md)
**Related:** [../multimodal/README.md](../multimodal/README.md)

---

## What it is

An MoE FFN layer with:

- **Routed experts.** $N$ identical experts, top-$K$ routing per token (Youtu-VL 2.0: $N=128$, $K=8$). Routing is modality-independent — any token may route to any expert.
- **Modality-specific shared experts.** One always-on shared expert *per modality*. A text token activates the text shared expert; a vision token activates the vision one. Modality is a discrete tag attached to the token at embed time.
- **Separate load-balancing biases.** The aux-loss-free bias used to push the router toward uniform expert usage is computed *per modality*. The text bias tracks only text tokens' per-expert load; the vision bias tracks only vision tokens'. The two are applied additively based on the token's modality tag.
- **Optional modality-gated memory modules.** E.g. a text-only N-gram memory that activates only when the modality tag is text.

## How it works

```
token t with modality m ∈ {text, vision}  →  tag(t) = m

router scores:
    s_i(t) = h_t · e_i                             (modality-independent)
    s_i'(t) = s_i(t) + bias_m,i                    (modality-specific additive bias)
top-K indices = top_K(s'(t))

layer output:
    y_t = Σ_{i ∈ top-K} g_{i,t} · FFN_i(h_t)
        + FFN_shared^{m}(h_t)                      (modality-specific shared expert)
        + mod_memory^{m}(h_t)                      (if memory module active for m)

bias update (aux-loss-free, per modality):
    bias_m,i ← bias_m,i - γ · (load_m,i - target_m)
```

The routed-expert pool is global and freely used; modality gets expressed only through the shared / memory / bias parallel paths.

## Why it matters

Prior multimodal MoE work either:
- Trained one unified routing stack and hoped experts specialize to modalities (implicit), or
- Hard-partitioned experts into modality pools (explicit, but loses cross-modal transfer).

MMoE threads between: **routed experts are shared across modalities** (cross-modal transfer preserved), but **shared experts, biases, and memory are modality-specific** (per-modality adaptation added where it's cheap). The aux-loss-free bias split in particular matters when token-count ratios between modalities are skewed — a global bias pushed by text tokens would mis-balance the vision router and vice versa.

Youtu-VL 2.0's reported wins: competitive multimodal averages (63.16 vs Qwen3.5 63.77) at a fraction of active parameters, with +6.37 long-context lead at 256K.

## Gotchas & tricks

- Modality tag must be clean — any mis-tagged token applies the wrong bias and hurts both branches.
- Shared-expert cost is per-modality, so adding a third modality (audio) multiplies the shared-expert budget. Cheap at 2 modalities, worth revisiting at 3+.
- With fine-grained MoE (many small experts), the modality bias is smaller than aux-loss-free's dominant corrections — don't rely on it to balance a 1:10 modality mix on its own.
- Latent-MMoE variant (half-dim experts at double count) was ablated by the Youtu team and left a 27% throughput penalty; full-dim MMoE was shipped.

## Sources

- Paper: Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory — Tencent Youtu — arXiv:2611.40926 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.40926)
