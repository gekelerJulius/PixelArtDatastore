# § 4f. A learned head over the prompt cosines beats the prompt formula with sources held out (2026-09-14)


§ 4e's probe had three subreddits of negatives. By 2026-09-14 a person had
labelled not-pixel-art across every source: 424 `p` answers in the suspects
decks, whose cards were drawn on the outlier axes and never on `notpix`, so
they are the non-circular set. Against the 4,482 keeps in the same decks
(`probes/medium_gate.py`):

| held out whole | cards (not pixel art) | zero-shot `notpix` | logistic, vector | LightGBM, 24 prompt cosines + vector |
|---|---|---|---|---|
| r/PixelArt | 1,874 (63) | 0.828 | 0.914 | **0.948** |
| r/IndieDev | 381 (211) | 0.704 | 0.837 | **0.890** |
| r/gamedevscreens | 182 (105) | 0.711 | 0.826 | **0.881** |
| hf:opengameart | 611 (25) | 0.978 | 0.968 | 0.976 |

Family folds pooled: 0.953 zero-shot, 0.984 LightGBM (bootstrap 95%
0.981-0.988) - flattered by lpc's 1,542 all-positive cards, which is why the
source rows are the result. Adding 14 file scalars (`pixel_scale`, colours,
`aa`, `dither`, ...) moved r/PixelArt 0.948 -> 0.952, inside the seed spread,
so the head does without them and without § 4e's format shortcut.

§ 4e's objection does not reach this: the features are still the prompt list's
cosines, and a logistic over those 24 alone reaches 0.934 on r/PixelArt. What
was wrong was the fixed max-minus-max, not the prompts.

Which kind, on `human_medium` (`probes/medium_kinds.py`): the nearest MEDIA name
zero-shot is 0.53 balanced accuracy; a multinomial logistic on the vector, 5-fold
over the five kinds with 30+ labels, 0.877. Those labels came mostly from the
notpix queue, so it says a few dozen answers per kind suffice, not what the rate
is. With all seven kinds and family folds (`pad medium --fit`, 2026-09-14):
0.632, and the gap is exactly the starved kinds - digital painting 3/10,
screenshot 0/5, vector 4/7, against 3d render 112/118 and UI/text 107/114.
Hence the medium deck deals a stratum per kind under 100 answers.
