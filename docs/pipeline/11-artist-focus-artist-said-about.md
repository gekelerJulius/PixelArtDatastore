# 11. `artist-focus` — what the artist said *about the picture*

> **Since 2026-10-16 it runs on Qwen3-VL-4B**, the shared `qwen3-vl` entry. On 300 distinct post texts the 4B says NONE
> where the 8B did 0.947 [0.915, 0.969] of the time, against the 8B re-run's own 0.993, and its extracts paraphrase the
> 8B's (word Jaccard 0.61 against the re-run's 0.93; `probes/focus_4b.py`, docs/measured/captioners.md § 14ja). `attrs`,
> the reader its "ahead of attrs" ordering below was for, is retired; `align` and the fine-tune's pairs read it.


The next stage trusts the artist's words above all four vision models, and on
the reddit sources those words are mostly not about the picture: a devlog, a
release date, a wishlist link, and the subject somewhere in the middle or not
at all. This pass distils `meta` down to the part that describes the artwork
and writes it to `image_side.artist_text`. `meta` itself is never touched.

Three things it is worth knowing:

* **`""` is an answer.** It means the post said nothing about the image, which
  on r/gamedevscreens is common and correct. `NULL` means the stage has not
  reached the row. Pending is the stamp `focus_at IS NULL` (on rows with
  `has_meta`), so an empty answer still leaves the pending set.
* **One call per distinct text, not per row.** A pack post covers every asset
  it announced: 618k pending rows carry 55k distinct texts, and one
  (`[LPC Expanded] Sit, Run, Jump, & More`) is shared by 58k images. `focus()`
  groups rows by text before it asks anything, and memoises for the life of the
  process. 13 days to about one.
* **Short text is passed through without a call.** Below `FOCUS_MIN` (120
  chars) the text is a title and already is what it says; distilling it costs a
  call to be told the same thing and risks drifting off the artist's own nouns,
  which is the whole reason this slot outranks four models.
* **It extracts, it never describes.** Asked to describe the artwork from a
  devlog that never mentions it, the model invents a subject out of the only
  nouns it has ("a roguelike combat scene") — and that fabrication then lands
  in the slot `attrs` trusted most. Told the opposite, it discards any text that
  mentions a game at all: 26 of a 30-row sample came back `NONE`, including
  "Nissan HardBody Trophy Truck" and "the test greenhouse scene". The few-shot
  examples in `FOCUS_PROMPT` are what holds both ends; prose rules alone got
  one failure or the other.

It shares `caption-qwen3-vl`'s model on the same llama-swap and its scene-first
order, so the two run back to back without a model swap. Until 2026-10-16 it
ran immediately ahead of `attrs`, so that `attrs` never read a row this stage
had not seen.
