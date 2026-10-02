## 14ge. One handle on two sites inside one proved family is one person: 424 merges without a card

`author.reposts`, `probes/author_merge.py shared`, entry 109 part 6,
2026-10-02. The owner's rule for a cross-site merge was the same handle plus
the author space's agreement, cut on 150 of their cards. Their call the same
day: a shared exact copy, integer rescale or recolour is a valid merge signal
on its own.

`reposts` already walks every proved family for the names under it. It now
reads `variant` (recolour) families beside `copy` (which holds the integer
rescales), and for every family writes an `author_alias` edge, origin
`handle+copy`, between two keys with one handle on two site families. A
recolour family under *two* handles still flags nothing: that is an edit of
someone's sprite, not a repost. A re-run replaces its own edges.

**424 edges**: pixilart+reddit 171, pixeljoint+reddit 145, pixeljoint+pixilart
102, itch+reddit 4, itch+pixeljoint 2. They fold **14,691 live rows into 381
authors** that were two or three before. pixeljoint is 45,512 named of 145,717,
so its two lines grow with the backfill.

The author space was not asked, and agrees anyway. Of the 777 same-handle
candidates § 14ga scored, 133 = 0.171 [0.145, 0.200] share a family; their
centroid cosine is p50 **0.963** against 0.905 for the 644 that do not, AUC
**0.816**. § 14ga's same-site-different-handle null separated from the
candidates at about 0.65, so the family is the sharper of the two signals,
which is the reason it does not wait for the cut. The 644 remain the
handle+space rule's business and the owner's 150 merge cards.

No precision is quoted: nobody has looked at these pairs. What would make one
wrong is two people with one handle on two sites, one of them posting the
other's image - and `reposts` could not have told that from the artist
posting twice either, which is why § 14gb's fix left those families alone.
Undo is `DELETE FROM author_alias WHERE origin = 'handle+copy'` and `pad
authors`.
