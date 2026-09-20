# § 14bb. `emb_image` is nowhere near isotropic, and making it isotropic fixes nothing we have (2026-09-08)


LeJEPA's claim is that the optimal embedding distribution is isotropic Gaussian
and that every other SSL recipe's heuristics - stop-gradient, EMA teacher,
whitening - exist only to approximate it; SIGReg enforces it directly. That
makes the question askable off stored vectors, before any training, and in two
halves. `probes/aniso.py`, 40,000 random `emb_image` rows, 1152 dims:

| | measured | isotropic would be |
|---|---|---|
| \|\|mean vector\|\| | **0.8264** | 0.0050 |
| pairwise cosine | p50 **+0.6827**, p99 +0.9191 | 0 ± 0.0295 |
| effective rank | **113.6** of 1152 | 1152 |
| top eigenvalue | 16.6% of variance (top 10: 41.8%) | 0.09% |

The vectors are a narrow cone: nearly parallel on average, using a tenth of the
directions available. On the paper's own terms this corpus is close to the
worst case, which is the encouraging half. The other half kills it.

**Subtracting the mean makes it isotropic for free, and changes nothing that
matters.** Centred pairwise cosine is p50 **-0.0280**, so the cone is a rigid
offset rather than a curved manifold. Re-running § 14ba's margin on centred
vectors:

| | raw | centred |
|---|---|---|
| background cosine p50 | 0.6839 | **-0.0437** |
| images above 0.95 per query | 2 of 20,000 | **0** |
| margin p50 | +0.0031 | +0.0104 |
| within 0.05 of violating | 486 of 500 | 353 of 500 |
| **families violating** | **211 of 500 (42%)** | **206 of 500 (41%)** |

Typical separation improves and the *errors do not move*. So the property LeJEPA
is built to install is one we violate spectacularly and one whose absence is not
causing our failures: 41% of proved variant families still lose to a random
negative in a perfectly isotropic space. Isotropy is not the binding constraint
here; knowing what a sprite is, is.

**Feasibility is better than it looks, and is not the reason to decline.** 53%
of the corpus (552,007 of 1,037,304 cleaned) is natively **<=64x64** and 60% is
<=128. At 64x64 the whole corpus is a **12 GB** uint8 memmap against 78 GB free,
so the decode that dominates every SSL epoch disappears; a ViT-S at 64 tokens is
~2 days of 4070 for a 100-epoch run. That is a bookable pass by this repo's
standards. The reasons to decline are the two above it and one more: a
JEPA-family model is **image-only**, and `align`, `notpix`, `pad search` and
entry 5 are all cross-modal, so it cannot replace `emb_image` for its actual
consumers without a text tower bolted on - which is an unpublished architecture,
not a documented dependency.

**What would revive it.** Entry 1's image-tower LoRA on `variants` pairs is the
same question asked at 1/20th the cost, and its result is the gate: if adapting
SigLIP2 closes § 14ba's 42%, the domain gap is adaptable and a from-scratch
model is redundant; if it does not budge, the ceiling is in the pretrained
features and this becomes the entry.
