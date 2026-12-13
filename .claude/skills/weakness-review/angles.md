# The angles to brainstorm across (step 2e of the weakness review)

Write down at least one concrete suspicion per angle for the run under review, then add what the list misses.

**The goal and its measure**
- Does each metric measure what the goal says?
- Is a passing number reachable at all with this design: crop size, scene
  size, the bench's reals?
- Which statistic or critic has nobody tried yet, and which tell would the
  next one find? Cover colour counts, palette size, run lengths, dithering,
  outlines, symmetry, text, tiling, empty space and edges.
- Human-visible flaws that no metric catches: look at the draws next to
  reals yourself.

**Data, before the model**
- What is in it: subjects, sizes, aspect ratios, taste scores, sources,
  near-duplicates, recolour families and animation frames.
- What is wrong in it: mislabels, junk alpha, scaled or JPEG-damaged files,
  UI screenshots, borders, watermarks.
- What the filters cut, and whether that matches the goal's "big scenes".
- Rows built but unused, and stored signals not fed in: vectors, tags,
  captions, facets, authors, `pix_conf`, variants.
- Train/bench leakage, the held-out split, and duplicates across it.
- Sampling weights against the target mix.
- Augmentation: is it inside the medium, and is it missing where it would
  be free?

**Conditioning and control**
- Every input the model gets: is it read (an ablated-input loss), is it
  right, and is it there at draw time in the same form as in training?
- Inputs that would make the target learnable and are not given yet.
- Drop rates, guidance scale, and the unconditional path.
- How a deployed draw gets its conditions: a prior over them, or a copy
  from reals.

**Representation**
- Tokenisation: what it keeps and what it rounds away.
- Vocabulary size against use, and dead or overloaded tokens.
- Each stage's hand-off format, and its information loss end to end.
- Resolution, block size, and what crosses block borders.

**Architecture**
- Receptive field and context length against scene size.
- Depth and width against data size.
- Positional encodings, window edges, attention masks, and KV-cache
  correctness.
- Whether the chain's split is itself the bottleneck.

**Objective**
- Teacher forcing against free running (exposure bias), and the label
  smoothing or temperature the loss implies.
- What the auxiliary losses (REPA and its like) pull towards.
- Per-token weighting: flat areas dominating the loss, rare structure
  under-weighted.

**Optimisation and training dynamics**
- LR, warmup, batch, gradient clipping hit rate, EMA horizon and weight
  decay.
- Loss curves per stage and per data source.
- Train against held-out gap: overfitting or underfitting.
- Steps seen per row, and plateaus that are an LR or data problem.

**Sampling and decoding**
- Temperature, top-k/p, cfg and order; per-stage temperatures; seeds.
- Mismatch between the ancestral sampling and the training distribution.
- Draw-time inputs no training batch ever looked like.

**The finisher and hops**
- What G9 and `T.fill` change, whether they can repair or only degrade, and
  colour assignment from the donor palette.

**Evaluation hygiene**
- Noise floors and seeds.
- Whether the bench is a fair sample of the target; its crop, size and
  taste mix.
- Circular judges.
- Metrics that saturate, and metrics that disagree with each other: find
  out why.
- An eval cadence that hides a regression.

**Engineering and correctness**
- Bugs: shadowed names, off-by-one in crops, flips that break text, dtype
  and autocast drift, cache invalidation (md5-named caches), resume
  restoring everything.
- Determinism, and a stale checkpoint used as the judge.

**Cost and allocation**
- Card share per job; idle card or CPU; eval share against its 10% budget.
- Data-loader stalls (utilisation beside the rate), and compile.
- Throughput of the deployed sampler against the time budget.

**Research and the big picture**
- What a recent paper does for the same failure.
- Whether the whole approach is still the cheapest route to the goal, or a
  different family (a diffusion head, an MaskGIT-style order, retrieval,
  copying with edits) would close the gap sooner.
- What the last five results jointly say that none says alone.

**Process**
- Experiments whose outcome could not change a decision.
- Queued runs a newer result has made stale.
- Settled decisions whose premise has since changed. Name the new evidence,
  but do not reopen them yourself.

Then ask what this list has missed for *this* run, and add it.
