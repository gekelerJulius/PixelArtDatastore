# Alternatives

previous: [Is the design sound?](03-is-the-design-sound.md) · part of [Plan, compose, paint: the review before it is
built (2026-10-28)](../plan-compose-paint.md) · next: [Implementation checks](05-implementation-checks.md)

| alternative | what it buys | status |
|---|---|---|
| **retrieval plan, sampled** (top-k from the pool) | a planner with no training; distribution-matched by construction | picks at pool8 0.560, no better than argmax (0.549): sampling is not needed for layout |
| **planner LLM, fine-tuned** on (qwen3-vl, florence2) pairs | samples p(dense \| terse) in corpus words | next, if a plan moves pool8 |
| **plan as an image**: SDEdit from a retrieved pool real's pool8 | layout fixed exactly, no text to misread | pool8 0.790 -> 0.69 at t 0.7 and 0.85 (§ 4); blocks survive at 0.7, blurred plan next |
| **re-caption the pool with layout words** (Qwen3-VL, "where is what") | denser plans than florence2 | only if florence2 plans move pool8 and still leave a gap |
| **SigLIP(plan, image) best-of-N** | a selector that reads the plan, not a loss | after the composer reads plans |
| CADS, APG, interval CFG, FDG | guidance diversity | already run, small effects (why-guidance-works.md) |
| more CFG tuning | | swept above |

The image plan is the sharpest test of the composition claim. If drawing from a retrieved real's 8x8 layout
takes pool8 to chance and SigLIP down, then layout is the whole coarse tell, and a text plan is only one way to
supply it.
