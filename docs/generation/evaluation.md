# Evaluation


`pad bench gen`, in the spirit of `pad/bench.py` — measure, do not guess. The
store makes metrics available here that are not available to anyone else.

| Metric | How |
|---|---|
| **Grid integrity** | round-trip the output through `clean`. Does it find a consistent `pixel_scale`, and what fraction of pixels change when snapped? This is what separates pixel art from pixel-styled, and `clean` is the only tool that measures it |
| **Palette discipline** | output `n_colors` after clean vs. the count requested in the prompt |
| **Prompt adherence** | SigLIP2 cosine (generation, prompt), the space `align` already scores in |
| **Identity retention** | SigLIP2 cosine (generation, reference), **calibrated against** the cosine between two real frames of the same animation group — that gives a ceiling, not a bare number |
| **Is it pixel art** | `notpix`, unchanged, run on outputs |
| **Alpha correctness** | fraction of alpha values that are 0 or 255 |

Hold out whole groups. Report per-phase-checkpoint, not just final.
