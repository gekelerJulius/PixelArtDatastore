# Requirements


Fixed at the outset, and every choice below is downstream of them.

| | |
|---|---|
| GPU | one RTX 4070, **12 GB VRAM** |
| CPU / RAM | 20 threads (8 physical), ~80 GB DDR5 |
| Cloud | acceptable only if there is no feasible local route |
| Must do | text → single sprite at a **true native grid** |
| Must do | copy **style** from reference image(s) |
| Must do | copy **character** from reference image(s) |
| Target size | up to 512 px, scenes as well as sprites; resolution is negotiable |
| Transparency | wanted for sprites, if it can be had cheaply |
| From scratch | acceptable, if it measurably wins |

The corpus is diverse on purpose: isolated sprites and full scenes. Its
non-pixel art was retired by the medium gate and its files are purged, so
neither model trains on it ([sprite model](sprite-model.md#curriculum-a-quality-anneal-no-phase-1)).
