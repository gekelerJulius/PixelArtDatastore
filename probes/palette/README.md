# probes/palette: the native palette-index generator

This is the lead generator line: a small model that draws palette tokens on the pixel grid, coarse to fine. The
L4 raster AR draws 4 px blocks, L2 draws 2 px cells (raster or any-order), and G9's hop draws the pixels. The
design and every result are in [docs/generation/palette-index.md](../../docs/generation/palette-index.md) and its
[coarse-to-fine](../../docs/generation/palette-index/coarse-to-fine.md) log. What the line has learned is in
[learnings.md](../../docs/generation/learnings.md).

These are tracked copies of the `scratchpad/` files of the same names, taken 2026-11-15. They import each other
from this directory. Their data, checkpoints and logs stay under `scratchpad/` (`scratchpad/l4d2`, `scratchpad/l2`,
...). A queue that was already running keeps its own scratchpad copy. New queues run from here, and a change lands
here first.

| file | what |
|---|---|
| `tok.py` | palette-blind tokens: (absolute Oklab L band, hue slot in the band) |
| `g2_index.py` | G2: the token model and the bench helpers the later stages share |
| `g9_tree.py` | G9: two tokens a block; the last hop from 2 px to pixels |
| `g10_flow.py`, `g10e_flow.py` | G10 / G10e: the 2 px map by flow matching; L4 and L2 take G10e's data, coarse map and suite helpers |
| `g10e_data.py`, `l4_parts2.py` | the scene set (128-512 px, taste >= 3.0) and data v2's captions |
| `l4_ar.py` | L4: the 4 px layout, one block at a time (raster AR) |
| `l2_ar.py` | L2: 2 px cells on a 4 px map; `ANY=1` is the any-order variant |
| `l4_where.py` | stage isolation: each stage fed the bench's real input in turn |
| `check_l2any.py`, `check_keep4.py` | CPU checks on random weights; run each on its own (they set env at import) |
| `one_data.py` | G0 of the one model: data v3, whole images <= 128 px and windows, exact palettes (part 37) |
| `data_look.py` | what s64b's training windows are: kinds, crops, key colours, captions (part 37) |
| `v3_side.py` | the store's side data on v3: caption segments through SigLIP2's text tower, reject_p, group held (part 37) |
| `v3_sizes.py` | v3 rows by drawn size: the share under 32 and 48 px (todo 222, the captioner lineup) |
| `v3_roundtrip.py` | G0's gate: v3 rows decode back to their source exactly, opaque pixel for opaque pixel (part 37) |
| `deploy_chain.sh` | the deploy chain and its settings (`e2e_read.py`); read by `chain_paired.py`, `subject_match.py` |

```bash
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/check_l2any.py
./gpu-job.sh l2 env -u PYTHONPATH SRC=scratchpad/g10e DATA2=scratchpad/l4d2 .venv/bin/python probes/palette/l2_ar.py train
```

Every knob is an env var read at import, and nothing prints them. The record of what a run used is the queue
script that launched it (`scratchpad/queue*.sh`, and the log of the same number).
