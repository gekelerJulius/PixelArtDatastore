# The split


**Two models, not one.**

| | Sprite model | Scene model |
|---|---|---|
| Job | one subject, transparent, native grid | full scenes, 512 px, complex prompts |
| Base | **from scratch**, pixel-space DiT | **FLUX.2 [klein] 4B base**, finetuned |
| Latent space | none — RGB(A) pixels | VAE, damage undone afterwards |
| Resolution | ≤128 px native | 512 px, snapped back to native |
| Alpha | 4th channel, free | keyed out of a flat background |
| Text | tag-conditioned, narrow | free text, klein's own encoder |
| Curriculum | yes — all digital art, annealed to pixel art | no — pixel art only |
| Trains on the 4070 | yes | yes, as a LoRA |

They are different problems and they fail differently. A single model good
enough at both would need the semantic breadth of a web-scale pretrain *and* the
exactness of a pixel-space decoder, and nothing available has both.

The two meet at one interface: the sprite model's output, upscaled
nearest-neighbour, is a valid reference image for the scene model. See
[Handoff](#handoff-between-the-two-models).
