# § 14gi. qwen3-vl asked only about the noun head's top 10 adds +0.014 [+0.002, +0.026] on entry 101's deck, short of +0.02; only a top 50 clears the bar, and that is ~88 days of qwen3-vl (2026-10-02)

Entry 116 asked whether the one scorer that beat the head with its lower
bound above zero in § 14gg can be had corpus-wide. That scorer was a combiner
over the head, wd, the captioners and qwen3-vl's P(yes). qwen3-vl cannot be
asked about 2,000 nouns per image, but it could be asked about the head's top
k.

**Setup** (`probes/content_distill.py combine`, CPU). This uses the same 189
cards, the same 1,466 chips and the same image-grouped 5-fold combiner as
§ 14gg. In the shortlist arms a chip carries the teacher's answer only when
its noun is in the MLP head's top k over the 2,000 nouns for that image. It
also gets a flag that says it is in the top k. The answers are the ones on
file, so no asks were made.

```
                      pair AUC                d vs head
head                  0.873 [0.846, 0.903]
combiner              0.882 [0.855, 0.911]    +0.009 [-0.000, +0.017]
combiner + top5       0.882 [0.855, 0.911]    +0.009 [-0.003, +0.021]
combiner + top10      0.888 [0.862, 0.915]    +0.014 [+0.002, +0.026]
combiner + top20      0.890 [0.861, 0.917]    +0.016 [+0.003, +0.031]
combiner + top50      0.898 [0.872, 0.924]    +0.025 [+0.009, +0.043]
combiner + teacher    0.904 [0.874, 0.930]    +0.032 [+0.011, +0.052]
```

**Reading.** At k=10 the value gate fails: +0.014 against the +0.02 bar.
About two thirds of that is the combiner without the teacher, which needs no
asks. The teacher helps most on nouns the head ranks low, so a shortlist
keeps the cheap half of its value and drops the useful half.

The cost gate was not run. The 50k ask (`logs/pad-job-content-distill50k.log`)
measured 51.5 req/s through the same llama-swap entry. At k=50, the first
shortlist that clears the bar, the 7.86M live images are 393M requests,
or **~88 days** of qwen3-vl. The entry's kill line was the caption backlog,
about 2.5 days (attrs plus artist-focus). Even a 2x rate gain from a better
config would leave it 17 times over. A sample cannot move a number that far,
so it was not booked.

Entry 116 is closed. Content tags stay the student head's. A teacher at
score time is the right tool only for a question asked about a few images,
such as a deck or a search shortlist, and not for the corpus.
