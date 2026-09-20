# § 2b. The captioner bench cannot resolve the differences it is used for (2026-09-02)


`bench.score_captions` embeds each caption with `embed.texts` and counts a hit
when the nearest ground-truth string is the right one.

*Corrected 2026-09-02:* this section first said that judge was SigLIP2's text
tower, and it is not — `embed.texts` is **Qwen3-Embedding-0.6B**, a general
text embedder with no exposure to this domain. `align` is the stage that uses
SigLIP2's text tower (`embed.query_text`), and the AUC 0.68-0.76 in § 1 is
about that one. Everything measured below stands; only the explanation was
wrong, and it was the tidier story rather than the checked one.

144 knownworld sprites, bootstrapped over images, 4000 resamples:

| captioner | R@1 | 95% CI | fam |
|---|---|---|---|
| florence2 | 0.229 | [0.167, 0.299] | 0.472 |
| qwen3-vl (pipeline PROMPT) | 0.222 | [0.160, 0.292] | 0.375 |
| qwen3-vl (bare-noun prompt) | 0.201 | [0.139, 0.271] | 0.479 |
| joycaption | 0.188 | [0.125, 0.250] | 0.472 |

qwen3-vl − florence2 = **−0.007, CI [−0.062, +0.049]**. The smallest difference
this eval set can call at 2σ is **0.057**.

**Two live decisions rest on margins below that floor.** `attrs.rank()` is
size-conditional because florence2 beat joycaption 0.435 to 0.442 family at
16-32px and lost 0.287 to 0.313 at 128px — margins of 0.007 and 0.026. And
`pipeline.py` records that `pad bench caption` "picked joycaption over
qwen3-vl:8b, which scored worse on every eval set". Neither is established.
Nothing needs ripping out, but neither should be cited as measured.

**The metric disagrees with a human read on 5 of 20**, in both directions:
`Pixel sword` for a *greatsword* and `knight in armor` for a *darkknight*
scored as misses, while `Green apple` for a *tree* and `humanoid figure` for a
*face* scored as hits. A 25% disagreement rate cannot adjudicate a 0.007 gap.

**And the blind read orders the models opposite to the bench.** florence2 wins
the bench by 0.007 and loses the blind test 7-right/12-wrong against
qwen3-vl's 11/4. Both cannot describe caption quality; § 2's protocol is the
one with a human in it.

**A cautionary result from this same session.** On the 20 blind sprites the
prompt looked like the dominant variable — the short blind prompt scored 0.600
against the pipeline `PROMPT`'s 0.350, larger than any model swap in the table.
Repeated at n=144 the effect is *zero*: 0.201 vs 0.222, CI overlapping. Twenty
images has a standard error near 0.11. Nothing measured on 20 is a result;
§ 2's blind scores are a signal to follow, not a number to optimise.

Scoring only the caption's first sentence lifts *family* (qwen3-vl 0.375 →
0.507, florence2 0.472 → 0.500) and leaves R@1 untouched: the style-and-colour
sentence `PROMPT` asks for does dilute the embedding, but only at the coarse
grain that was already fine.

**Consequence: fix the ruler before believing any captioner decision.** 144
images is the whole fine-grained yardstick, and it cannot see a 0.03 change.
Score subject correctness against a ground-truth noun directly rather than
through a text-embedding cosine, and grow the set until 0.03 is 2σ (n ≈ 1000).
