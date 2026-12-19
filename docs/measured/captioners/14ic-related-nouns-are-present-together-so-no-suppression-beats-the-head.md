# § 14ic. Related nouns are present together, so no way of suppressing them beats the head as stored (2026-10-11)

§ 14ib left one direction open: re-read the noun head after its top noun with
something that comes from the image and not from caption co-occurrence.
`probes/noun_explain.py` tries the three that need no fit, each taking the
head's top k nouns in turn (k = 1, 3, 12), on the owner's 5,754 answered chips
(717 images, 2,849 present), paired against the head as stored (no caption-rate
shift) on § 14ib's two rulers. CPU only, three minutes beside the pipeline.

* **explain** - matching pursuit: project the top noun's direction out of the
  centred image vector and score every noun on what is left. Direction: the
  head's weight column (`W`), SigLIP's text embedding of "pixel art of a
  <noun>" (`text`), or the mean vector of the 200,000 training images whose
  caption has the noun less the mean of all (`proto`).
* **nms cos** - subtract `lam * cos+(W_k, W_j) * z_k` from every other noun.
* **nms syn / hyper / sib** - the same with WordNet in place of the cosine:
  a shared synset (454 vocabulary pairs), then also an ancestor within three
  steps (3,512), then also a sibling (34,410; sword and dagger).

**The premise fails before any arm is scored.** All of these remove
redundancy, and the chips record presence. For every related pair the owner
was asked about on one image:

| relation | pairs asked together | both present, of those with either | 95% |
|---|---|---|---|
| any two nouns | 20,329 | 5,072 / 15,017 = 0.338 | [0.330, 0.345] |
| WordNet sibling or closer | 993 | 385 / 805 = 0.478 | [0.443, 0.513] |
| WordNet ancestor or closer | 201 | 117 / 174 = 0.672 | [0.597, 0.742] |
| WordNet synonym | 22 | 12 / 17 = 0.706 | [0.440, 0.897] |
| head cosine over 0.3 | 302 | 206 / 263 = 0.783 | [0.729, 0.832] |

The nearer two nouns are, by the dictionary or by the head's own weights, the
more often both are there: 0.783 for the head's lookalikes against 0.338 for a
random pair. The owner's worry about a dagger beside a sword is the sibling
row, and it is half the time. What the head cannot tell apart is mostly two
names for things that are both in the picture (trunk/canopy, night/moon,
armor/knight, bottle/cork), not one thing counted twice.

**So every arm is at or below the head** (within-image 0.8634 [0.8518,
0.8750], same-noun 0.8068 [0.7825, 0.8312]; k = 3, the other k read the same
way and are in the probe's output):

| arm | within one image | same noun, across images |
|---|---|---|
| explain text | -0.0034 [-0.0074, +0.0009] | -0.0016 [-0.0049, +0.0018] |
| explain W | -0.0250 [-0.0331, -0.0174] | -0.0220 [-0.0335, -0.0107] |
| explain proto | -0.1192 [-0.1344, -0.1055] | -0.1358 [-0.1621, -0.1103] |
| nms cos, lam 0.25 | -0.0016 [-0.0036, +0.0004] | -0.0003 [-0.0030, +0.0025] |
| nms cos, lam 1 | -0.0160 [-0.0227, -0.0103] | -0.0100 [-0.0182, -0.0024] |
| nms syn, lam 1 | -0.0020 [-0.0038, -0.0006] | -0.0016 [-0.0035, -0.0003] |
| nms hyper, lam 1 | -0.0169 [-0.0221, -0.0121] | -0.0096 [-0.0149, -0.0055] |
| nms sib, lam 1 | -0.0378 [-0.0459, -0.0299] | -0.0221 [-0.0304, -0.0145] |

* The arms that do nothing are the ones that barely move a logit: `explain
  text` (the text direction has little of the image vector in it), `nms cos` at
  0.25 and `nms syn` (22 pairs). Each is bounded: `nms cos 0.25` is no better
  than +0.0004 within an image, an eightieth of what the caption-rate shift
  cost (0.0319, § 14ib).
* Every arm that moves a logit loses, in proportion to how much it moves:
  more steps, a larger `lam`, a wider relation. `proto` is the largest move
  (a prototype is most of any image of its kind) and the largest loss.
* Not run: the same tables with the sign turned (a top noun *raising* its
  lookalikes). The rate table says that is the direction with something in
  it, but it is a commitment again, and `nms cos` at 0.25 bounds what a small
  one could do to +-0.004.

**Limits.** The rulers cannot see what suppression is for: a caption that
says "sword" and "blade" is wordier, not wrong, and no chip marks that. A
de-duplication pass over a caption's nouns is a writing question and would
need its own ruler. WordNet senses are the first two per word with no
disambiguation ("star" is a sibling of "girl"). 22 synonym pairs is too few
to say anything about synonyms alone.

**Verdict.** Not adopted, any of them. Two measurements now say the head as
stored is the best reading of its own logits (§ 14ib's chain and offset, and
these); the noun head improves by a better fit, not by a decoder on top.
