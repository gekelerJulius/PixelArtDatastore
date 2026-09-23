## 65. A purged rejection cannot be restored from its url (low priority)

* **Status quo** - `pad purge` unlinks the file behind 1.47M rejections
  (§ 14ds). The row, the `meta.url` and the `emb_retired` vector all stay, but
  `ingest.restore` only re-reads the path: a purged one fails
  `features.extract` and lands back in `rejects` as `unreadable:`. 87-100% of
  rows per bucket carry a url or a post page.
* **Improvement** - restore fetches the url first when the file is gone, so
  the review tiers stay as reversible as the rule says they are. Yardstick:
  the share of a 200-row sample of `manual_review` whose url still serves the
  same `sha256` - under ~50% and the url is not the backup it looks like, and
  the entry closes in favour of never purging that tier.
* **Code ready** - partial: `scrape.py` already fetches and `restore` already
  has the row in hand; it is one branch plus the sample.
* **Time** - ~1h, no card. Nothing needs it until someone restores one.
