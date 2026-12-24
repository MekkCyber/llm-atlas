# Weight Locking
*Depth — deterministic structural transforms that make common weight-edit attack directions no-ops.*

**TL;DR:** A class of defenses against [weight-space-attack](weight-space-attack.md): apply a deterministic (no-key) transform to the model's weights so that the directions an attacker most wants to edit — "refusal directions," rank-1 bias injections, direction ablations — become non-functional on the transformed model. Edits still apply, but they land in a null-space the model doesn't use.

**Prereqs:** [_attacks](_attacks.md), [weight-space-attack](weight-space-attack.md)
**Related:** [safety-case](safety-case.md), [refusal-suppression](refusal-suppression.md)

---

## What it is

A **weight lock** is a structural transform $f$ on the trained model that satisfies:

1. $f(M)$ computes the same function as $M$ on inputs (lossless / near-lossless).
2. The directions $\{v_i\}$ that an attacker would target to disable safety behavior in $M$ map, under $f$, into directions that no longer modulate safety when edited.
3. No secret key — the lock is deterministic and open. Safety under Kerckhoffs.

Think of it as a change-of-basis in weight space that preserves input-output behavior but reshuffles *which* weight-space directions carry the refusal circuit. An attacker's editor LLM, trained on prior transformer anatomy, no longer knows where to point.

## How it works

Two main lock families reported in the 2026 paper:

**1. Refusal-direction obfuscation.**
The attack relies on identifying a refusal direction $r$ in the residual stream and either ablating it or injecting its complement. The lock rotates the residual basis within each layer by a deterministic orthogonal $Q_\ell$, chosen to spread the refusal direction over many coordinates. The weights $W_\text{out}^{(\ell)}, W_\text{in}^{(\ell+1)}$ are adjusted ($W_\text{out} Q_\ell^\top$, $Q_\ell W_\text{in}$) so the layer-to-layer map is unchanged, but the attacker's "edit this one direction" recipe now needs to edit dozens of correlated directions simultaneously — much harder for an interactive editor to find.

**2. Weight-sharing locks.**
Layers are tied by a fixed random projection schedule: certain blocks are reparameterized so their effective weight matrices are shared affine readings of a single underlying tensor. An edit to block $i$ unavoidably disturbs block $j$'s computation, making targeted refusal-only edits produce large collateral benign-task damage — which the editor's probe detects and rejects, closing the attack loop.

Both locks are **deterministic**: given the public lock-spec and the pre-lock model, any defender can reproduce the locked model. There is no hidden state the attacker could steal.

## Why it matters

- **Changes the economics for open-weight releases.** Without a lock, the "RL-safety-trained" line of defense is porous. With a lock, the attacker's editor budget grows by one or two orders of magnitude for the same refusal drop.
- **Composable with other defenses.** Locks sit under refusal training, under circuit-breaker–style representation-level safety, under watermarking. None of those are substitutes.
- **Doesn't require closed weights.** The security argument isn't "attacker can't see the transform." It's "attacker can see the transform and still finds no short edit recipe."

Reported results in the paper: both locks recover most of the refusal-rate loss introduced by the interactive weight-space attack on Qwen3-4B-SafeRL and on weight-shared looped-transformer variants.

## Gotchas & tricks

- **Not a silver bullet.** Locks make targeted attacks harder; they don't block *fine-tune-away-safety* data attacks (that's a different access path). Pair with monitoring and capability-elicitation evals.
- **Lossless is a strong claim.** The orthogonal-basis variant is exactly lossless; the weight-sharing variant may require a fine-tuning pass to re-close the quality gap introduced by the sharing constraint.
- **Downstream fine-tune compatibility.** Users fine-tuning the locked model still inherit the lock structure. That's good for safety; it may surprise users whose LoRA / merge recipes assume a vanilla basis.
- **Attacks will adapt.** An editor LLM can in principle learn to attack *locked* models by searching in the correlated-direction subspace. The current paper's results are early; cat-and-mouse continues.
- **Deterministic ≠ public.** Even with no secret, the defender has an incentive to publish the lock-spec openly: any community-found weakness becomes a fix for the next release.

## Sources

- Paper: *When the Model Holds the Scalpel: Breaking and Locking LLM Alignment in Weight Space* — Dai & Xu, 2026 — [arXiv:2612.35476](https://arxiv.org/abs/2612.35476) — introduces both lock families.
- Related: *Refusal in Language Models Is Mediated by a Single Direction* — Arditi et al., 2024 — the target direction locks obfuscate.
