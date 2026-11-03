# 14kp — Every caption part adds to retrieval; the noun tags alone are the second weakest part

**Claim.** How often each part of an Iris training caption finds its own image among 878 pool images, read by CLIP
B/32 (R@1, with the interval):

| part | R@1 | R@10 | minus qwen title |
|---|---|---|---|
| florence2 | 0.615 [0.582, 0.647] | 0.896 | +0.124 [+0.087, +0.163] |
| qwen full caption | 0.613 [0.580, 0.645] | 0.911 | +0.122 [+0.090, +0.155] |
| qwen title + noun tags | 0.579 [0.545, 0.612] | 0.901 | +0.088 [+0.057, +0.117] |
| qwen title + author title | 0.542 [0.509, 0.575] | 0.887 | +0.051 [+0.024, +0.077] |
| qwen title | 0.491 [0.457, 0.525] | 0.861 | — |
| noun tags ("It shows a, b, c.") | 0.287 [0.257, 0.318] | 0.700 | −0.204 [−0.241, −0.166] |
| author title | 0.180 [0.155, 0.207] | 0.426 | −0.311 [−0.349, −0.276] |

The noun tags are the most *precise* part (0.877 per tag, § 14jd), but on their own they identify the image worst
after the author title. Adding either one to the title helps. A caption built from every part, with random drops,
is what the numbers support. A tags-only condition is not.

**Why asked.** The owner (2026-11-03) wanted to know whether Iris should always get the noun list, the author title
where it agrees, or everything. § 14ko had just found florence2 contradicting its title on 18.5% of details.

**Method.** `probes/caption_parts_retrieval.py`. It draws up to 1,000 rows (878 had a florence2 caption, an author title and a stored vector) from Iris' pool (gated, lossless, pref_pred ≥ 4,
sides 128–512, with an author title, `TABLESAMPLE SYSTEM (2) REPEATABLE (0)`, seed 0). The tags are `nouns.tags` on
the stored vector. Images go in at integer NEAREST, composited on black. CLIP reads both sides because the tags are
a head on SigLIP2's image vector, and a SigLIP read would score them by construction. Paired differences are a
bootstrap over images.

**Limits.**
* CLIP stops at 77 tokens, so florence2, the full caption and the mixes are read on their first ~60 words. They are
  lower bounds, and Iris' encoder has no cap.
* CLIP was trained on sentences, so a bare list may read worse than it is.
* Retrieval rewards whatever is distinctive, true or not. A florence2 detail that is wrong but specific still helps
  it here (§ 14ko).
* This ranks how informative each part is. Whether the generator follows prompts better is the training arm's
  question.
