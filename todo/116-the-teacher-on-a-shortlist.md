## 116. qwen3-vl on the noun head's shortlist, combined on the owner's chips

* **Status quo** - the noun head reads entry 101's deck at 0.873 on the 189
  cards qwen3-vl was asked about, the teacher at 0.889. A logistic combiner
  of head logit, wd, captioner mentions and the teacher's P(yes), fit on the
  owner's chips out of fold, reads 0.904: +0.032 [+0.011, +0.052] over the
  head and +0.015 [-0.001, +0.032] over the teacher (§ 14gg). It is the only
  scorer that has cleared the head with its lower bound above zero. The
  student levers are spent: corpus-wide signals alone add +0.004.
* **Improvement** - content tags written by asking qwen3-vl only about each
  image's top-k nouns from the head, then combining. **Yardstick, two
  gates, in order:**
  1. **Cost (a sample, before anything is built).** Ask the yes/no prompt
     about the head's top 10 on 1,000 md5-ordered live images through
     llama-swap. Read the img/min against `nvidia-smi`, and work out the
     corpus days and how much they slow `caption`, which shares the entry.
     Kill if the corpus takes longer than the caption backlog does.
  2. **Value.** `verify`'s top-k simulation with the combiner refit out of
     fold at k=10. It must beat the head by >= +0.02 with its lower bound
     above zero. The full-teacher arm above is the upper end; a shortlist
     misses what the head ranks low.
* **Code ready** - partial. `content_distill.verify` simulates top-k from the
  answers on file, `combine` is the combiner, and `content_vlm.ask` is the
  prompt. Missing: the k-restricted combiner (~20 lines) and a stage, which
  only gets written if both gates pass.
* **Time** - ~30 min of code plus ~1h of qwen3-vl for gate 1, ~30 min for
  gate 2. A stage after that is its own estimate.
