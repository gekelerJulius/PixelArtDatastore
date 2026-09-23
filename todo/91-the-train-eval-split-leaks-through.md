## 91. The train/eval split leaks through variant families and dupe edges

* **Status quo** - [data-selection.md](../docs/generation/data-selection.md)
  splits by `group_id` and lets NULL-group rows split per image. A recolour
  family (`variant_id`) or a suspected duplicate (`dupe_edges`) crosses
  groups freely, so one member in train and its recolour in eval reads as
  generalisation when it is memorisation. Nothing holds out an author, which
  is the only test of "does it draw in a style it has not seen".
* **Improvement** - split on connected components over `group_id` ∪
  `variant_id` ∪ `dupe_edges`, and reserve an author-held-out slice (a few
  hundred `(source, author)` pairs, all their rows) beside the in-distribution
  eval. Yardstick, answerable today on the CPU: draw the split the doc
  describes over `sprite-core`'s predicate and count eval rows with a
  variant or dupe-edge neighbour in train. **Kill if** under 0.5% of eval;
  otherwise the component split goes into the doc and into build step 1,
  and the same count after it is 0 by construction.
* **Code ready** - partial. The relations are all stored; the components are
  one `scipy.sparse.csgraph.connected_components` over their edge list.
* **Time** - ~2h, CPU only.
