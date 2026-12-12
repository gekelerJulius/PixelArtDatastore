# 175. Moonshots: change what the generator learns from, not how it samples

* **Status quo** - deploy (Iris + scene LoRA + DDO) is pixel 0.558 / SigLIP 0.869 on `scene128`
  (floor 0.43 / 0.475); PLAN 1 h is 0.612 / 0.651. Every sampler-side arm since 2026-10-20 has
  landed inside about ±0.05 of those (weight mixes, time splits, guidance, palette finishes).
  Retrieval alone (nearest pool real, no model) scores 0.544 / 0.538, so the bench rewards lookup
  and novelty is now part of the bar (`probes/novelty.py`: reals' nearest-pool cos p50 0.885,
  share ≥ 0.9 0.383).
* **Improvement** - an arm with both critics inside the floor's ±0.05 **and** share ≥ 0.9 within
  about 0.1 of the reals' 0.383. Four bets with gates ([moonshots](../docs/generation/moonshots.md)):
  M1 corpus-as-renderer (killed), M2 scale (rank-128 capacity gate, then a rented full fine-tune
  on the owner's OK), M3 retrieve-then-edit (killed: t 0.5 SigLIP 0.777 at 0.875 near-copy share),
  M4 projected GAN on SigLIP/DINO features.
* **Code ready** - yes for M1-M3's gates (`probes/patch_real.py`, `scratchpad/m3.sh`,
  `scratchpad/rankgate.sh`, `iris_caption.py` `LORA_RANK` / `MAX_SKIP`); M4 no.
* **Time** - M2's gate ~2 h of card: rank 128 at MAX_SIDE 512 OOMed (28% skipped steps, then a crash, 2026-10-29), rerun
  both ranks at MAX_SIDE 384 after T7; M2's cloud half is a few
  hundred dollars of rented H100.
