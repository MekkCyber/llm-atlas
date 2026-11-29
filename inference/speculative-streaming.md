# Speculative streaming (action-level)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A speculative-decoding-style trick adapted to *action-conditioned world models*: before the user presses a key, pre-generate possible continuations for 1–8 plausible next actions in parallel. When the user's action lands, commit the matching continuation and discard the others. Cuts input-to-display latency sharply — on ViZDoom, 620 ms → 208 ms median, with 5B model at 480p @ 16 fps on one H100.

**Prereqs:** [README](README.md)
**Related:** [../multimodal/README](../multimodal/README.md)

---

## What it is

Standard speculative decoding speculates on the next *tokens* a slow model will emit; a small draft model proposes, the big model verifies cheaply, and accepted drafts become the output. Speculative streaming (ShowNow) speculates on the next *action* a user will take, generates a whole latent-video continuation for each candidate in parallel, and commits whichever matches the actual user input.

The commit unit is a **single latent** (one latent-space frame-chunk), so a wrong speculation costs at most one latent of re-generation — roughly one frame-time.

## How it works

1. **Candidate action set.** A policy proposes 1–8 likely next actions, configurable per application. For a WASD-style game the set is small (4–8); for a general world model it's drawn from a history-conditioned action distribution.
2. **Parallel rollout.** The world model generates one latent-length continuation for each candidate action, in parallel on the same GPU (batched inference, amortizing attention and KV cache).
3. **Commit on input.** When the user action arrives, the matching continuation is decoded to pixels and streamed. If no candidate matched, generate from scratch for one latent.
4. **Roll forward.** The committed continuation's final state becomes the next step's prefix; the discarded rollouts are thrown away. Repeat.

Throughput scales with batched-rollout efficiency: 8 candidate futures at 5B model, 480p, 16 fps, on one H100.

## Why it matters

World models and interactive video (Genie, Oasis, Decart) are bottlenecked by **input-to-display latency**, not throughput: you don't care that the model can generate at 60 fps if the first frame after a key press takes 600 ms. Speculative streaming is the first technique that directly targets the "press key → see result" path, and 208 ms median latency is in the "actually feels responsive" range for interactive content.

## Gotchas & tricks

- **Coverage/fidelity tradeoff.** More candidates = higher match rate = lower latency, but the extra parallel rollouts eat into fidelity and long-horizon consistency (because each rollout gets less compute). Paper's sweet spot is around 4–8 candidates.
- **Policy quality matters.** A bad candidate-action distribution means most speculations miss, giving you worst-case latency (full re-generation). A simple uniform distribution across pressed-recently keys often beats a learned policy for small action spaces.
- **Latent granularity picks the cost of a miss.** Finer latents = cheaper misses, but higher overhead per commit. Coarser = cheaper per commit, more expensive miss.
- **Doesn't help offline generation.** The win is entirely from the "we didn't know the input yet" slack. For non-interactive generation, standard speculative decoding is the relevant trick.

## Sources

- Paper: *ShowNow: Fine-Grained Speculative Streaming for Responsive World Models* — Fang & Shou, 2026 — [arXiv:2611.34693](https://arxiv.org/abs/2611.34693).
- Related: *Speculative Decoding* — Leviathan et al., 2022 — token-level speculation.
- Related: *Genie* / *Oasis* — the interactive world-model class this targets.
