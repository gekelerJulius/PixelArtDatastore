# § 14dk. Entry 2: `<CAPTION>` names the subject as often at 1.6x the rate, and scores higher on align for being short (2026-09-15)


`probes/florence_task.py`: both task tokens over the 648 `opus` subjects with a
decodable file and a vector, in memory, 32 warm-up images unscored; subj@12
and the align cosine (`align.MODEL`'s text tower on the stored image vector)
paired by image against `<MORE_DETAILED_CAPTION>`.

| caption | subj@12 | align cos | words | ms/img | card |
|---|---|---|---|---|---|
| stored `florence2` | 0.330 | 0.1444 | 86 | - | - |
| `<MORE_DETAILED_CAPTION>` (today) | 0.330 | 0.1445 | 86 | 97 | 96% 185W |
| `<CAPTION>` | 0.330 | **0.1618** | 11 | **61** | 95% 193W |

The fresh detailed arm reproduces the stored captions exactly (subj +0.000,
cos -0.0000 [-0.0005, +0.0003]), so the corpus holds what this code writes.

* **Subject: equivalent within +-0.037** ([-0.036, +0.037]) - a third of what
  the merge earns on tier 0 (+0.111, § 12b). Not an equivalence at the
  merge's resolution.
* **The align cosine rises +0.0174 [+0.0144, +0.0205], and it is not evidence
  of a better caption**: the text tower reads 64 tokens, so an 86-word caption
  is truncated and diluted where an 11-word one is all subject. A switch would
  move every florence2 row's align score by about a sixth of `GATE` (0.109) -
  more rows would clear the gate for the same words - which is a recalibration,
  not a gain.
* **Rate**: 97 -> 61 ms/img, 1.6x. Corpus-wide that is 18.6h -> 11.7h, but the
  corpus already holds its florence2 captions, so the only saving on existing
  rows is none; a switch is a re-caption plus `align` and `embed-text` behind it.
* **The unmeasured half is the merge.** `attrs` reads the 86 words; whether it
  names subjects or colours worse from 11 is the yardstick a switch needs, and
  this probe does not ask it. Nothing changed.
