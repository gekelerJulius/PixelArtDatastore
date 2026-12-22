# § 14jb. Speculative decoding on the 4B: a Qwen3-VL-2B draft is 0.45x (n-max 3) and 0.27x (n-max 8), because it accepts 7.2% and 2.7% of its tokens without seeing the image; ngram-mod is 0.99x (2026-10-16)

todo/147. § 14ja found the 4B decode-bound: 465 s of slot decode against 62 s
of prompt eval on the 547-row ruler. Drafting is the textbook answer to a
decode-bound model, and its output is the target's by construction, so the
yardstick was the rate alone, killed under 1.15x.

## What ran

* The pipeline was stopped and llama-swap unloaded.
* Each arm served Qwen3-VL-4B Q8 through `probes/serve-gguf.sh`, using the
  `build` binary and the production flags (`-np 6 --kv-unified`, q8 KV,
  `-c 12288`, `-ngl 99`).
* Each arm captioned the corpus ruler with `probes/cheap_teacher.py gen`.
* Draft-model flags: `-md Qwen3VL-2B-Instruct-Q8_0.gguf -ngld 99`, q8 draft KV,
  `--spec-type draft-simple`.

| arm | img/min | x plain | card | peak VRAM | drafted tokens accepted |
|---|---|---|---|---|---|
| plain 4B | 354.4 | 1.00 | 88%, 179 W | 7.1 GB | |
| + 2B draft, n-max 3 | 159.0 | **0.45** | 88%, 160 W | 9.7 GB | 3,238 of 44,748 = 7.2% |
| + 2B draft, n-max 8 | 96.6 | **0.27** | 87%, 165 W | 9.7 GB | 3,254 of 120,056 = 2.7% |
| + `ngram-mod` | 351.7 | 0.99 | 88%, 179 W | 7.2 GB | 13 of 1,534 = 0.8%, on 23 of 547 captions |

The plain 4B repeats § 14ja's 357.4 to within 1%.

## Why

* **The draft never sees the picture.** The 2B's GGUF is the text model,
  and the image goes through the target's mmproj only. So the draft guesses
  a description of an image it cannot see, and 93-97% of its guesses are
  rejected. Every rejected token is still a verify position in the 4B's
  batch.
* **ngram drafting finds nothing to copy.** A caption is ~23 words with
  almost no repeated n-grams, so it drafts on 4% of captions and changes
  nothing.

## Trap: `-md` alone does nothing

This build infers the speculative type from the draft GGUF's metadata, and
the Qwen3-VL-2B file carries none. With `-md` alone the draft loads, no
speculative context is made, and the server runs at the plain rate with no
`draft acceptance` lines in `print_timing`. That run read 1.00x and looked
like a finding. It was not one. `--spec-type draft-simple` is required.

## Identity check

Two plain runs agree on only 312 of 547 captions, so greedy decode across six
batched slots is not bit-reproducible. The n-max 3 arm matches the plain run
on 322 of 547, which is inside that noise. The rate decides this, not the
texts.

## Decides

Entry 147 is closed. A draft model would only help on this path if it read
the image. The candidates are Qwen3-VL's MTP head or an EAGLE head trained
on the 4B's hidden states. The first does not ship with the GGUF, and the
second is a training project bigger than 146. Neither is worth an entry while
the scene backlog is ~40 h.
