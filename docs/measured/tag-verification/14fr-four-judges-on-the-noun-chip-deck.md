# § 14fr. Four judges on the noun chip deck: Opus 5.5 is closest to the owner (kappa 0.777), the two local models rank the same (pair AUC 0.904 / 0.903), and their ensemble is worth +0.006 (2026-10-02)

Entry 101's chip deck is the owner's yes/no on (image, noun): 2,743 chips on
340 images, 1,409 of them yes. `probes/noun_judges.py` asks four other judges
the same thing about the same image - "Does it contain <noun>? Answer yes or
no." - and scores each against the owner and against each other.

* **qwen3-vl** and **Bonsai 2 27B** - llama.cpp, one request per chip, the
  image first so every noun of an image shares it as a prefix. P(yes) of
  yes+no from the first token's logprobs, cut at 0.5 for the yes/no columns.
* **Opus 5.5** and **Sonnet 5.5** - Claude Code subagents, ten images per
  agent, handed the same PNG the endpoint is sent. Yes/no only.

Intervals are 95% over 1,000 bootstraps of images, because the chips of one
image are not independent. "Pair AUC" is `content_chips.pairs`: the share of
same-noun (yes, no) chip pairs ordered right, 15,627 pairs.

```
judge             says yes  accuracy              precision  recall  kappa vs owner        pair AUC
opus-5.5             0.515  0.888 [0.875, 0.902]      0.890   0.893  0.777 [0.748, 0.804]  -
sonnet-5.5           0.503  0.871 [0.857, 0.885]      0.883   0.864  0.742 [0.715, 0.770]  -
qwen3-vl+bonsai2     0.548  0.858 [0.843, 0.871]      0.839   0.896  0.716 [0.685, 0.742]  0.910 [0.891, 0.927]
bonsai2              0.473  0.853 [0.839, 0.867]      0.887   0.817  0.706 [0.678, 0.734]  0.903 [0.883, 0.921]
qwen3-vl             0.576  0.845 [0.831, 0.859]      0.811   0.910  0.689 [0.661, 0.716]  0.904 [0.884, 0.921]
```

The owner says yes to 0.514.

**The local models err in opposite directions and rank the same.** At 0.5
Bonsai misses 258 of the owner's yeses and adds 146; qwen3-vl misses 127 and
adds 298. Their pair AUCs are 0.903 and 0.904. So the difference between them
is where the cut sits, not how they order the chips.

**Every model agrees with the other models at least as much as with the
owner.** Cohen's kappa on all 2,743 chips:

```
              owner  bonsai2   opus   qwen  sonnet
owner             -    0.706  0.777  0.689   0.742
bonsai2       0.706        -  0.776  0.752   0.780
opus-5.5      0.777    0.776      -  0.749   0.876
qwen3-vl      0.689    0.752  0.749      -   0.725
sonnet-5.5    0.742    0.780  0.876  0.725       -
```

## The ensemble

`noun_judges.py ens qwen3-vl bonsai2` takes the equal-weight mean of the two
logits. Paired against each member on the same resampled images:

```
ensemble - qwen3-vl   pair AUC +0.0062 [+0.0011, +0.0116]   accuracy +0.0131 [+0.0062, +0.0193]
ensemble - bonsai2    pair AUC +0.0075 [-0.0022, +0.0181]   accuracy +0.0055 [-0.0069, +0.0172]
```

The gain over qwen3-vl is real and small. Over Bonsai alone it is not told
from zero, and its upper bound of +0.018 accuracy is about half of the 0.035
between Bonsai and Opus. The opposite errors mostly do not cancel: the
ensemble misses 147 and adds 242, which is qwen3-vl's profile, and its kappa
with qwen3-vl is 0.935 against 0.815 with Bonsai. A weighted or calibrated
blend was not tried; fitting the weight on this deck needs a held-out split.

## Rates

| | req/s | prefill tok/req | slots |
|---|---|---|---|
| qwen3-vl (llama-swap, the pipeline's entry) | 30.6 | 45 | 6 |
| Bonsai 2 (PrismML llama.cpp fork, port 8091) | 1.3 | 257 | 4 |

qwen3-vl reuses the image prefix, so a noun costs 45 tokens. Bonsai did not:
816 of 1,091 logged requests were placed by LRU and not by prefix match, and
each of those re-read the image (216-408 prompt tokens, about 3 s). The server
ran without `--cache-ram 0`. `-np 1` with one worker is the likely fix and is
untested. The card's utilisation was not recorded for either run, so neither
rate is a ceiling. As measured the ensemble costs about 25x qwen3-vl's card
time for +0.006.

## Caveats

* The Claude judges saw all nouns of an image in one context, so their
  answers are not independent per noun the way the local models' are. That
  may raise their rows and the 0.876 between them.
* The four judges were scored on the deck the owner answered, and none was
  tuned on it. The ensemble has no fitted weight either.
