## 65. A purged rejection cannot be restored from its url (low priority)

* **Status quo** - `pad purge` unlinks the file behind 1.47M rejections
  (§ 14ds). The row, the `meta.url` and the `emb_image` vector all stay, but
  `ingest.restore` only re-reads the path: a purged one fails
  `features.extract` and lands back `rejected` as `unreadable:`. 87-100% of
  rows per bucket carry a url or a post page.
* **Improvement** - restore fetches the url first when the file is gone, so
  the review tiers stay as reversible as the rule says they are. Yardstick:
  the share of a 200-row sample of `manual_review` whose url still serves the
  same `sha256` - under ~50% and the url is not the backup it looks like, and
  the entry closes in favour of never purging that tier.
* **Code ready** - partial: `scrape.py` already fetches and `restore` already
  has the row in hand; it is one branch plus the sample.
* **Time** - ~1h, no card. Nothing needs it until someone restores one.

**Closed 2026-10-09.** § 14hk (`probes/purge_restore.py`): **13.5%
[0.091, 0.190]** of a 200-row sample of the `manual_review` tier have a url
that serves the row's own bytes — under the 50% bar, so the url is not the
backup the entry assumed. 80% of the tier is a sheet cell cut by the cutter
deleted in b36f521, which no page leads back to (**0/157 [0.000, 0.023]**),
and every one of the tier's 145,451 urls is a post page, never a file url.
Harvested files are the reachable half (27/43 [0.467, 0.770]) and
`purge.refetch` already reaches them. The answer is the gate the entry asked
for: `manual_review` is out of `purge.REVIEW`, so `pad purge` never unlinks a
manual-review file, and the LABELLED guard moved to `reject_suspect`;
`tests/test_purge.py`'s `test_files_never_purge_manual_review` is the check.
Tier: 212,922 rows, **200,618 (94.2%) already have no file**.
