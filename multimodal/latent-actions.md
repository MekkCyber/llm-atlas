# Latent Actions (from Video)
*Depth — learning action pseudo-labels from unlabeled internet video to pre-train Vision-Language-Action models.*

**TL;DR:** Robot data is expensive; internet video is nearly free but has no action labels. A latent-action model learns to explain scene dynamics in video with a small discrete code — those codes serve as *pseudo-actions* for pre-training a VLA, which is then adapted to real robot actions with a tiny labeled dataset. The technique is the main lever pushing VLA capability past the robot-data bottleneck.

**Prereqs:** [attention](../fundamentals/attention.md), [transformer-block](../architectures/transformer-block.md)
**Related:** [causal-self-forcing](causal-self-forcing.md)

---

## What it is

A two-model pipeline:

- **Latent action tokenizer** — a video model that, given two adjacent frames $x_t, x_{t+1}$, predicts a short discrete code $a_t \in \{1, \dots, K\}$ summarizing the inter-frame dynamics. Trained with a reconstruction / world-model objective: the code plus $x_t$ should let a decoder predict $x_{t+1}$.
- **VLA pre-trainer** — a transformer trained next-token-style on `(text_instruction, frames, latent_actions)` triples, so the model learns to predict the next latent action given context.

After pre-training, a thin adapter maps latent actions → real robot joint commands, fine-tuned on a small labeled robot dataset.

MiDiVLA adds two refinements:

- **Multi-scale decoupling.** Model dynamics at multiple time scales simultaneously; constrain only the coarsest scale to carry action-relevant signal (fast texture/camera motion goes into finer scales).
- **Temporal composition branch.** Enforces that latent actions compose over time — a long clip should decompose into a sequence of short-clip latent actions that reconstruct the whole.

## How it works

Training the tokenizer:

1. Sample frame pairs $(x_t, x_{t+1})$ from unlabeled video.
2. Encode to latent space, quantize with VQ-VAE-style codebook into action codes.
3. Decoder tries to reconstruct $x_{t+1}$ from $x_t$ + code. Loss: reconstruction + codebook commitment + degeneration constraint (forcing dynamics into the coarsest scale) + temporal composition.
4. Discourage trivial solutions (e.g. code encoding $x_{t+1}$ directly) via a bottleneck on code size and the coarsest-scale constraint.

Training the VLA:

1. Pseudo-label internet video with the tokenizer: every frame pair gets a latent action.
2. Pre-train the VLA on `(instruction, frames, latent_actions)` sequences with next-token loss over all three modalities.
3. Adapt with a small labeled robot dataset via a thin projection from latent actions to joint-space commands.

## Why it matters

VLA scaling is bottlenecked by labeled robot data. Latent actions open up internet video (orders of magnitude larger) for pre-training without needing any human to label actions. MiDiVLA reports SimplerEnv success rising 52.1% → 64.6% and real-world Franka tasks going 38.7% → 61.7% with EgoDex pretraining. This matters because it means **generalist VLAs no longer need labeled data to improve at scale** — they can improve on YouTube.

The latent-action idea also transfers: any domain with cheap unlabeled dynamics (gameplay, mouse trajectories, dashcam video) can be labeled this way for its own foundation model.

## Gotchas & tricks

- **Code-size vs. dynamics.** Too few codes and the model loses expressiveness; too many and reconstruction ignores dynamics (it uses the code to encode frame content directly). The bottleneck is the critical hyperparameter.
- **Camera motion contamination.** Internet video is full of camera pans that look like actions. Augment with camera-stabilized clips and penalize codes that correlate with large-magnitude camera motion.
- **Scale decoupling isn't free.** The multi-scale objective doubles the training cost. The paper's degeneration constraint is a cheaper proxy that gets most of the gain.
- **Adapter capacity matters.** Too-thin an adapter from latent → joint actions and the fine-tuning is capacity-bottlenecked, not data-bottlenecked. Scale the adapter to the number of joints × action chunk length.
- **Not all latent actions transfer.** Latent actions learned from third-person video don't trivially map to first-person robot embodiments; pretraining on embodiment-matched video (e.g. EgoDex for a Franka arm) helps.

## Sources

- Paper: *MiDiVLA: Pretraining Vision-Language-Action Models with Multi-Scale Decoupled Latent Actions from Internet Videos* — Zhao et al., 2026 — arXiv:2612.16918.
- Prior art: LAPA (Latent Action Pre-training), GENIE, Video Pre-Training (VPT).
