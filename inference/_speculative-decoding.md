# Speculative decoding

*Taxonomy — draft a chunk cheaply, verify or correct it with the target, pay one target call per chunk instead of one per token.*

**TL;DR:** Autoregressive decoding pays a target-model forward pass per token. Speculative decoding breaks that 1:1 by **(1) drafting** several tokens cheaply, then **(2) verifying** them with one parallel target call. When the draft is accepted, you got multiple tokens per target call; when not, you fall back. Modern variants differ in *where the draft comes from* (external small model, self-drafting head, retrieval, non-Transformer drafter) and *what the target does with it* (accept/reject vs correct-and-redraw). The modern defaults are self-drafting heads (EAGLE/Medusa-style) for LMs and task-matched drafters (Spancast for code, draft-and-correct for diffusion) for structured workloads.

**Related taxonomies:** (none — this is the first `inference/` taxonomy)
**Depth files covered here:** [spancast](spancast.md) · [draft-and-correct-decoding](draft-and-correct-decoding.md)

---

## The problem

Autoregressive decoding is sequential at the *target* model: each token needs the previous token's output. The target is big; the tokens are small. If a cheap process can guess the next few tokens accurately enough, the target can verify them in one batched call — and the big cost stops scaling with token count.

Two pressures shape every variant: **acceptance length** (how many drafted tokens actually clear verification, on average) and **draft cost** (what the draft forward pass burns). Wins come from raising the former without inflating the latter.

## The shared pattern

Every speculative scheme has the same three slots:

1. **Draft** — a cheap source of $k$ candidate tokens. Can be an independent small LM, a draft head bolted onto the target, a retrieval table, or a non-Transformer drafter.
2. **Verify** — one parallel forward pass of the target on the drafted span. Produces per-position logits and (implicitly) per-position accept/reject decisions.
3. **Fallback** — what happens on rejection. Classical schemes accept the prefix and sample the first rejected token from the target's distribution; draft-and-correct schemes instead let the target *refine* the draft in a single call.

Masked parallel tree decoding generalises slot (1): instead of a single candidate span, draft a tree of likely branches and prune after verification.

## Variants

| Technique | Where the draft comes from | Fallback on rejection | When it wins |
| --- | --- | --- | --- |
| Independent small LM (classic) | A separate small LM trained on same data | Sample from target | Baseline; limited by draft/target vocabulary misalignment |
| EAGLE / Medusa (self-drafting heads) | Lightweight heads bolted onto the target | Sample from target | General-purpose LM serving; modern default |
| Retrieval drafting | N-gram / substring lookup | Sample from target | Repetitive outputs; weak outside exact repeats |
| [spancast](spancast.md) | Non-Transformer stateful drafter + tree | Sample from target | Code / structured outputs; zero-shot across targets |
| [draft-and-correct-decoding](draft-and-correct-decoding.md) | Cache-aware student drafter (SpecWAM) | **Target corrects or redraws in one batched step** | Diffusion / flow heads with a 10-step denoiser |

Techniques without a depth file yet: EAGLE, Medusa, Lookahead Decoding, PLD (Prompt Lookup Decoding), REST.

## How to choose

- **Generic text generation at serving** → EAGLE/Medusa-style self-drafting heads. Lowest integration cost; a well-understood sweet spot.
- **Code or structured outputs** → a task-matched drafter such as [spancast](spancast.md). Transformer drafts leave acceptance length on the table here.
- **Diffusion / flow heads** → [draft-and-correct-decoding](draft-and-correct-decoding.md). The denoiser's sequential steps are the bottleneck, and correction + redraw squeeze more out of each target call than accept/reject.
- **Repetitive outputs with heavy prefix reuse** → retrieval drafting as a *supplement*, not a replacement; cheap and composable.

Draft width (tree size) is the first latency knob; raise it until the verify-side batch limit bites.

## Adjacent but distinct

- [../pre-training/mtp.md](../pre-training/mtp.md) — Multi-Token Prediction trains the target to emit multiple tokens per step. Orthogonal to speculative decoding, and sometimes used to *produce* a self-drafting head.
- Continuous batching / paged attention — serving-layer techniques that stack independent requests; combine with speculative decoding, don't replace it.
- Parallel sampling (best-of-$N$) — independent trajectories, not drafted-then-verified; different cost profile.

## Sources

- Paper: *Fast Inference from Transformers via Speculative Decoding* — Leviathan et al., 2022 — the foundational draft-and-verify formulation.
- Paper: *EAGLE / EAGLE-2 / Medusa* — self-drafting heads built onto the target; the modern LM-serving default.
- Paper: *Native Draft Architectures for Speculative Decoding in the Coding Era (Spancast)* — Su & Huang, 2026 — [arXiv:2612.05048](https://arxiv.org/abs/2612.05048).
- Paper: *SpecWAM: Draft-and-Correct Decoding for Real-Time World Action Models* — Li et al., 2026 — [arXiv:2612.05210](https://arxiv.org/abs/2612.05210).

---

## Conventions

- **Filename:** `_speculative-decoding.md`.
- **Folder placement:** `inference/`, same folder as the depth files it links to.
- **Scope:** inference-time draft-verify-and-correct schemes. Training-time multi-token prediction lives in `pre-training/mtp.md`.
