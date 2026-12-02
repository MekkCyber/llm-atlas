# Code-Based World Models
*Depth — using executable source code as the state representation of a world model, instead of pixel or latent-video rollouts.*

**TL;DR:** Video-generation world models produce plausible frames but drift: object counts, positions, and occlusion relations degrade over long horizons. Code-based world models replace the visual state with a *program* that, when executed, renders the scene. State transitions are edits to the program. Because the program is executable, structural invariants (object permanence, exact counts, geometric relations) are preserved by construction. The Eidetic Code World Model paper is the first to push this as a complete stack for long-horizon visual reasoning.

**Prereqs:** [../multimodal/README.md](../multimodal/README.md)
**Related:** [../post-training/_rl.md](../post-training/_rl.md)

---

## What it is

A world model whose latent state $s_t$ is a piece of source code (typically Python with a renderer, or a scene-graph DSL). An LLM policy proposes edits to $s_t$ given the action $a_t$, producing $s_{t+1}$ as a new program. The observation $o_t$ is obtained by *running* $s_t$ — rendering, simulating, or executing the code — and comparing to the real environment image.

The core bet: structure is cheap and exact when written as code; appearance is expensive and only approximate from any generative model. Choose the medium that matches each.

## How it works

```
real image o_t  ──┐
                  ├─▶ LLM edits code: s_t → s_{t+1}
action a_t    ──┤       (add object, move object, change parameter)
                  │
                  ▼
         execute(s_{t+1}) → predicted observation ô_{t+1}
                  │
                  ▼
         loss = L(o_{t+1}, ô_{t+1})  (visual + structural)
```

- **State = source.** A Python or DSL program specifying objects, positions, parameters, and a renderer call.
- **Transition = diff.** The LLM proposes small, structured edits (insert/delete/update object, parameter changes). Edits are typed, so invalid transitions can be caught syntactically.
- **Observation = execution.** Running the program yields a deterministic image, by construction consistent with the state.
- **Grounding = render vs. real.** Discrepancies between rendered output and the actual environment image drive edits.

## Why it matters

World models are increasingly central to agent training (PAN 2, Mundo, Genie-style systems). Video-only world models lose geometric fidelity after seconds. Code world models trade visual realism for *exact* structural fidelity, which is what downstream planners / verifiers / RL rewards usually care about. For agents whose reward depends on state ("is the key in the box?") not pixels, code substrate is the cleaner API.

## Gotchas & tricks

- The LLM must emit valid code every step. Syntactic / typed DSLs help; free-form Python edits need a verifier or strong constrained decoding.
- Appearance is approximate: if your downstream task cares about photorealism (e.g. a visual policy trained on real pixels), you need a learned appearance model on top of the code output.
- The renderer is the bottleneck. Very detailed scenes slow rollouts; a fast, approximate renderer with correct geometry is usually the right tradeoff.
- Fits naturally with LLMs-as-world-models for symbolic / robotic / game domains; harder for unstructured natural scenes.

## Sources

- Paper: Eidetic Code World Model — Wenqing Tian, Qiang Liu, Liang Wang — arXiv:2611.28878 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.28878)
