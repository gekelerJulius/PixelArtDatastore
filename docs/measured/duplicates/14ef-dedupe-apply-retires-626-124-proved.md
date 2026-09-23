# § 14ef. `dedupe --apply` retires 626,124 proved copies; 46,281 recolour families remain (2026-09-20)


`pad dupes --dedupe --apply` over the whole corpus, ~8h. Retired every image
whose `sha256` equals a lower live id's, or whose `pix_sha` equals a lower live
id's *and* whose original files decode equal. No cosine, no threshold - the
difference from § 14by, where a cutoff took 417,268 images and a third of them
were not copies.

```
626,124 copies moved to `rejects` (files untouched)
live images  7,650,841 -> 7,115,340
```

The family census afterwards, live members only, size >= 2:

```
kind       families   members   >=5 members   biggest
variant      46,281   190,360         7,715       132
copy          2,873     5,892             7        59
```

The surviving `copy` families are the § 14cj case: `variants` proved them
copies off what `clean` wrote, but their *originals* do not decode equal, so
`--apply` correctly left them alone. No `sheet` or `animation` family has two
live members any more - the 1.43M cell retirement took those.

Two consequences for the embedder work (TODO 78). The positive-pair pool is
46,281 families / 190,360 images, against the 95k families `bench.evalset`'s
`variants` branch was written around, and 2.56M images are still pending
`sign`, so that number is a floor and `pad variants --group` wants a re-run
once the backlog clears. And the 0.982 cat@1 / 0.989 mAP `--set variants`
baseline was drawn from the pre-retirement grouping: it is still a regression
guard, but it is not a baseline until it is re-measured on this corpus.
