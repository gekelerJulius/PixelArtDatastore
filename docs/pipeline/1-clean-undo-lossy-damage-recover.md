# 1. `clean` — undo lossy damage, recover the native grid


A 16-colour sprite saved as JPEG comes back with thousands of colours and
ringing on every edge. Pixel art is piecewise constant on a grid, so the
original is recoverable: find the grid, take a per-block **median** (immune to
ringing, unlike a mean), then merge the colour cloud back to its palette. How
hard to merge is read out of the JPEG's own quantization tables — no heuristic
and no metadata needed.

Writes a lossless PNG at native resolution and points `clean_path` at it.
**Everything downstream reads `COALESCE(clean_path, path)`**, which is why
`CLEANED` (`clean_path IS NOT NULL`) is a stated precondition on every GPU
stage: with the two lanes running at once, a row could otherwise be embedded
and captioned from the JPEG-damaged original. Serially that was impossible;
concurrently it is only impossible because the dependency is written down.

It is first because it is cheapest per image and because every later stage
would otherwise measure, embed and caption the damage instead of the artwork.
Unreadable files get `clean_path = path` rather than being retried: a
permanent failure in the cheapest stage would starve everything below it.
