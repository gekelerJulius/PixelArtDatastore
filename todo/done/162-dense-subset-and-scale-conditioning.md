## 162. Detail by data and by canvas: train on the dense two-thirds, tell the model its native size

* **Status quo** - the detail gap is concentrated on canvases >= 144 px
  (fg edge 0.117-0.124 against the reals' 0.264; under 144 px 0.141-0.199
  against 0.240) and fakes track their prompt's density weakly (+0.17-0.20,
  § 14jx). The model is told the canvas only through its pixel count at 4x.
* **Improvement** - two cheap arms, run if TODO 160's losses help small
  canvases but not big ones, or help neither: (a) LoRA from `s9000` on the
  top two-thirds of the set by edge share (cut at the 0.146 tercile), so the
  mean it learns is a denser one; (b) native size and k in the caption
  ("drawn at 160x160 pixels") so scale is an input, not a guess from 640 px.
  Yardstick: fg edge >= 144 px towards 0.264 at no cost to pixel C2ST.
* **Code ready** - (a) a filter on `data.pkl` in `probes/iris_caption.py`
  (`style` already returns edge share); (b) a caption template line.
* **Time** - 1 h of card + 20 min bench each; ~15 min of code.

**2026-10-21: the dense arm is dropped.** It trains on a tilted distribution,
so its samples cannot match the full bench by construction. chain-r's ladder
also says the mean is not the limit (the x0 reaches the real as t -> 0). The
SIZE arm stays: it adds information without moving the optimum.

**Closed 2026-10-22.** The SIZE arm targeted the large-canvas detail gap, and DDO round 1 closed
three quarters of it from the same weights (fg edge 0.182 -> 0.245 against 0.264). The arm would
retrain from pre-DDO weights.
