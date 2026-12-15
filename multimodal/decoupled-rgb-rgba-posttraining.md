# Decoupled RGB–RGBA Post-Training

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A multi-objective diffusion post-training recipe that **runs RGB raster-quality RL and RGBA transparency continual-training as two separate branches**, then **merges them via on-policy distillation** into one deployable model. Keeps the RGB branch from being dragged down by sparse transparency data, keeps the RGBA branch from forgetting raster quality, and uses the four RGB task experts as teachers during the merge. Introduced in Qwen-Image-2.1.

**Prereqs:** [grpo](../post-training/grpo.md), [rejection-sampling](../post-training/rejection-sampling.md), [transformer-block](../architectures/transformer-block.md)
**Related:** [latent-aligned-rgba-vae](latent-aligned-rgba-vae.md), [hybrid-granularity-causal-attention](hybrid-granularity-causal-attention.md)

---

## What it is

Image generation foundation models that aim to serve both opaque and transparent output have a joint-training problem: transparent data is scarce (small fraction of available images), and training the two objectives together makes the raster quality on opaque images sag while the alpha channel underfits.

Decoupled RGB–RGBA post-training sidesteps the joint objective by **running two independent branches** on top of the shared RGB pretraining:

- **Branch A — raster-centric RL.** Four task experts (T2I-General, T2I-Portrait, T2I-Text, Edit-General) are trained with DiffusionNFT on the RGB VAE latents using existing reward models.
- **Branch B — transparency-aware continual training.** Starts from the RGB base; continues on mixed opaque/transparent data with a strong raster-to-transparency skew (19 : 1 in Qwen-Image-2.1), using the RGBA VAE latents.

These branches never interact during their training. The merge happens afterwards via **on-policy distillation**.

## How it works

Post-training proceeds in three stages after RGB pretraining:

1. **Raster-centric RL (Branch A).** For each of the four task experts, 10 optimization steps, LR 1e-5, Adam. Each step samples 80 prompts × 48 rollouts × 40 denoising steps and updates against its reward model.
2. **Transparency-aware continual training (Branch B).** 7.8 K steps at mixed 512/1024/2048 resolution; batch size 1200; LR 2e-5; Adam. Raster : transparency data ratio 19 : 1.
3. **On-policy distillation (merger).** Student initialized from Branch B (RGBA). Teachers:
    - The four RGB experts from Branch A (each teaching its own task distribution).
    - The RGBA Branch B model itself as an **anchor teacher** that prevents the student from drifting away from transparency.
    
    The student draws samples on-policy (one rollout per prompt) and distills toward the corresponding teacher's output distribution for that prompt's task. Sampling ratio across tasks:
    
    $$ \text{Edit-General} : \text{T2I-General} : \text{T2I-Text} : \text{T2I-Portrait} : \text{Transparency-Anchor} = 11 : 3 : 3 : 2 : 1 $$
    
    Trained for only 90 steps at LR 1e-5.

## Why it matters

- Isolates optimization dynamics. Each branch is tuned for its own objective; neither pulls the other.
- The four-expert decomposition of raster RL is important for leaderboard competitiveness (T2I-Text and T2I-Portrait need specialist training). A single joint RL run under-serves the tails.
- On-policy distillation is cheap (90 steps) and lets one deployable student recover most of each expert's strength plus transparency. The anchor-teacher trick is what keeps transparency from being forgotten during the merge.
- Reusable pattern for any multi-objective diffusion model where the sub-objectives interfere during joint training (e.g. style × realism, text × composition).

## Gotchas & tricks

- The **sampling ratio** across tasks during distillation is the single most important hyperparameter. Over-weighting Edit-General (11) reflects the paper's finding that editing capability is hardest to preserve during merging.
- The **anchor teacher** (RGBA model teaching itself) is essential; without it, the student drifts toward the RGB experts and loses transparency quality.
- The four-expert RL does not require four full checkpoints at serving — the merge is the deployment artifact. But it does require four parallel RL runs at training time.
- Transparent data skew (19 : 1 raster : transparency) is intentional; higher transparency fractions hurt opaque quality.
- Distillation is on-policy (student samples, teacher scores). An off-policy KD variant was not reported to work as well.

## Sources

- Paper: *Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model* — Qwen team, Alibaba — arXiv:2612.18943. Decoupled post-training + on-policy distillation sections.
- Background: *DiffusionNFT* — the raster-centric RL algorithm used in Branch A (existing method).
