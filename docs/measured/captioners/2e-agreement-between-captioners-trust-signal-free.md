# § 2e. Agreement between captioners is the trust signal, and it is free (2026-09-02)


809 hand-labelled subjects, asking how often qwen3-vl names the subject given
what the *other* captioners said. Agreement = the two share a content word.

| condition | n | qwen3-vl right | 95% CI |
|---|---|---|---|
| agrees with florence2 **and** joycaption | 298 | **0.544** | [0.487, 0.601] |
| agrees with wd-tagger | 302 | 0.520 | [0.464, 0.576] |
| agrees with florence2 | 455 | 0.516 | [0.470, 0.565] |
| agrees with joycaption | 557 | 0.443 | [0.402, 0.485] |
| *everything* | 809 | 0.389 | [0.355, 0.424] |
| disagrees with joycaption | 252 | 0.270 | [0.218, 0.325] |
| disagrees with florence2 | 354 | 0.226 | [0.184, 0.271] |

**Independence is worth more than quality.** wd-tagger scores 0.129 on its own
— the worst labeller in the table, an anime tagger out of domain — and its
agreement is worth as much as florence2's, which scores 0.299. It is wrong in
different ways, which is the only property an agreement signal needs.

This is entry 8's yardstick met: keeping the third of images where two
independent captioners corroborate the subject gives **0.544 against 0.389 on
everything**, and it costs no GPU at all — the captions are already stored,
and the test is a set intersection.

It is a **ranking, not a gate**, for the same reason § 1 gave for tag scores: a
0.544 ceiling is not a filter you can export from unconditionally. What it does
give is a defensible tier boundary, and a reason to drop the subject rather
than invent one on the 44% where nothing corroborates it.

**Not yet applicable corpus-wide.** Only 3% of images carry a qwen3-vl caption
today, so the rule waits on entry 0's recaption pass; `bench.agreement` is
written and tested, and the stage that stores it is not.
