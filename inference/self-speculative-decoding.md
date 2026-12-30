# Self-Speculative Decoding

*Depth — using a model's own weights as its own speculative drafter, via a parallel-decoding head trained into the same backbone.*

**TL;DR:** Classical speculative decoding uses a small *separate* drafter model to propose tokens that a large target then verifies in one pass. Self-speculative decoding removes the separate drafter: the target model is trained with two objectives in the same parameters — standard autoregressive next-token prediction *and* a parallel-prediction objective (e.g., block-diffusion-style denoising of a short span) — so that one forward pass can propose a span and a second pass can verify it. Introduced at scale by LLaDA3.0-Live (2026), which trains a 7.9B MoE backbone jointly on AR and block-diffusion losses for real-time voice decoding.

**Prereqs:** [README.md](README.md), [../architectures/transformer-block.md](../architectures/transformer-block.md)
**Related:** [../architectures/_moe.md](../architectures/_moe.md) · [../case-studies/llada3-live.md](../case-studies/llada3-live.md)

---

## What it is

A speculative-decoding recipe that eliminates the separate drafter model. One backbone, two objectives:

- **Autoregressive head.** Standard next-token prediction. Used for verification.
- **Parallel-prediction head.** Proposes multiple tokens in one forward pass. The concrete mechanism varies — block-diffusion denoising of a window of masked tokens (LLaDA3.0-Live), Medusa-style additional decoding heads, EAGLE-style continuation prediction, etc.

Both objectives share the same parameters during training. At inference, the same model does both roles.

Distinct from:

- **Classical speculative decoding** (Leviathan 2022, Chen 2023) — small *separate* drafter model.
- **EAGLE / Medusa** — add small drafter heads on top of a frozen target. The drafter heads are new parameters, trained separately.
- **Self-speculative decoding proper** — the drafting ability lives in the *same* parameters as the target, via a joint training objective.

The distinction matters operationally: a self-spec model has one checkpoint, one set of weights to serve, no drafter deployment to manage.

## How it works

At training time:

1. For each training example, apply **both** losses:
   - AR: standard $\log p_\theta(x_t \mid x_{<t})$ for each token.
   - Parallel: for a randomly chosen short span $[t, t+k]$, mask or corrupt the span and predict it from the surrounding context (block-diffusion style) — multiple denoising steps on short windows.
2. The two losses are summed with a schedule / weight.
3. The resulting backbone can serve either objective at inference by selecting the appropriate head / mode.

At inference time:

1. **Draft step.** Run the parallel head on the next $k$ positions. It returns a candidate span of $k$ tokens in roughly one forward pass.
2. **Verify step.** Run the AR head over the committed context + candidate span. For each candidate token, check whether it matches the AR distribution's sample (or exceeds an acceptance threshold).
3. **Commit.** Accept the longest prefix that passes. Reject the rest; fall back to AR for the next token after the rejection.

Because the parallel head produces $k$ candidates for one forward pass of the backbone, and the verify step is one more forward pass, the throughput ratio scales with the acceptance rate — same arithmetic as classical speculative decoding, but with a shared backbone.

### Why block-diffusion is a natural fit

Block-diffusion is already a *parallel* decoding objective: each denoising step predicts an entire window at once, conditioned on surrounding (unmasked) tokens. Training a Transformer to be competent at block-diffusion gives you a parallel decoder "for free" — no architectural changes beyond the training objective. LLaDA3.0-Live is the first system to exploit this at scale: the Thinker is a single MoE backbone trained with both AR and block-diffusion.

## Why it matters

- **Operational simplicity.** One checkpoint, one serving binary, no drafter alignment issues (drift between drafter and target as the target gets re-trained).
- **Natural fit for streaming workloads.** In voice agents (LLaDA3.0-Live), the Thinker generates short bursts between audio frames. Self-spec gives you the throughput of a drafter + target pair without the serving complexity, with latency budgets tight enough that the second model would otherwise be hard to fit.
- **Compatibility with MoE.** MoE backbones (sparse activation per token) compose cleanly: the parallel head and AR head share the same router and experts.
- **Path for text LLMs.** The idea — bolt a parallel objective onto the pretraining loss and get self-spec for free — should transfer to text-only LLMs. Expect follow-ups.

## Gotchas & tricks

- **Draft-verify gap depends on head alignment.** The parallel head and AR head live in the same weights, but they're *not* the same function. Acceptance rate reflects how well their distributions align — pre-training alone is not enough; a short joint fine-tune is often needed.
- **Window size is a hyperparameter.** Block-diffusion over a 4–8 token window is a common range for text; longer windows reduce acceptance, shorter ones reduce speedup.
- **Not a free speedup.** Training on both objectives increases training cost. The savings are at *serving* time, not training time.
- **Interacts with KV cache.** Both heads read the same KV cache. Implementations have to be careful about how the parallel head queries attention when the window extends into not-yet-committed positions.
- **Distinct from Medusa/EAGLE.** Those add drafter heads (new parameters) on top of a frozen or lightly-tuned target. Self-spec in the strict sense means the *same* parameters do both — any added heads are optional.

## Sources

- Paper: *LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex* — Ant Group / Inclusion AI, 2026 — [arXiv:2612.44721](https://arxiv.org/abs/2612.44721) — first large-scale AR + block-diffusion joint training for self-spec.
- Related: *Fast Inference from Transformers via Speculative Decoding* — Leviathan et al., 2022 — classical two-model speculative decoding.
- Related: *Accelerating Large Language Model Decoding with Speculative Sampling* — Chen et al., 2023 — companion classical work.
- Related: Medusa, EAGLE — drafter-head variants (separate parameters) this contrasts with.
