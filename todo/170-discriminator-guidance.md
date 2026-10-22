## 170. If DDO stalls on texture: discriminator guidance, then adversarial tuning with the flow loss kept

* **Status quo** - with chroma matched, the named-stats critic still reads
  0.779: luminance energy above half Nyquist 0.094 against the reals' 0.143,
  and soft share 0.25 against 0.10 (docs/generation/past-ddo.md). Rounds of
  DDO moved both (0.079 -> 0.094; 0.53 -> 0.25), so they come first.
* **Improvement** - only if two DDO rounds leave those two statistics flat:
  (a) discriminator guidance (Kim et al., ICML 2023, arXiv 2211.17091): a
  small time-conditioned pixel CNN on noisy fakes against noisy reals, its
  gradient added to v at sampling; (b) ADT-style tuning (arXiv 2504.11423):
  a frozen-backbone discriminator with light heads, the flow loss kept
  against discriminator hacking. Yardstick: the named-stats critic down with
  the two named critics held; the guiding discriminator is never one of the
  scoring critics.
* **Code ready** - no; DDO's fakes (`scratchpad/ddo*`) are the training set
  for (a).
* **Time** - (a) ~1 h of code and ~1 h of card; (b) a day, behind (a).
