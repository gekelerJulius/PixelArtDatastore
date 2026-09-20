# § 14cd. Five candidates measured on their own task: one tie that is a size flip, four losses, and a block that was already lifted (2026-09-10)


Every model in docs/model-research.md's two live lists, run on the slot it was
proposed for rather than argued about from its card. Nothing here is a new
metric: slot 1 is `pad bench embed`, slot 4/5 is `pad bench caption --set opus`
and `merged` through `attrs.run(blind=True)`, slot 7 is `pad verify`'s negative
control on the same 200 `opus` rows SAM3 was gated on.

**The headline is the one that is not a rejection.** Eagle2.5-8B ties the
incumbent captioner pooled and **beats it by +0.114 [+0.023, +0.205] on sprites
drawn below 32px**, which is the slice `attrs.rank()` exists for - and loses by
the same margin above it. § 2d's size flip, on a fifth model.

### What each one scored

Slot 1, `pad bench embed`, 500 pixelgpt sprites and the 154-sprite asset set,
cat@1 (GPU, pipeline stopped):

| | pixelgpt | assets | img/s | card | corpus pass |
|---|---|---|---|---|---|
| `siglip2` | **0.188** | **0.870** | 30.1 | 59%, 112 W | 11.2 h |
| `wemm` (WeMM-Embedding-2B) | 0.128 | 0.851 | 19.5 | 66%, 135 W | 17.3 h |
| `siglip2+wemm` | 0.172 | 0.909 | - | - | two passes |

Slot 4, subject accuracy at the 12-word budget on 200 `opus` rows (189 of them
carry a scorable subject), paired against the incumbent by
`probes/capgate.py`:

| | subj@12 | d vs `qwen3-vl` | <32px | >=32px | img/min | card |
|---|---|---|---|---|---|---|
| `qwen3-vl` (8B Q8, llama-swap) | **0.376** | - | 0.227 | **0.505** | ~200 (§ 14f) | - |
| `eagle2.5-8b` | 0.365 | -0.011 [-0.079, +0.058] | **0.341** | 0.386 | 67.7 | 89%, 178 W |
| `joycaption` | 0.296 | -0.079 [-0.153, -0.005] | 0.170 | 0.406 | 251.8 | 62%, 123 W |
| `qwen3.8-27b` (IQ2_XS) | 0.275 | -0.101 [-0.175, -0.026] | 0.205 | 0.337 | 40.8 | 87%, 182 W |
| `florence2` | 0.243 | -0.132 [-0.201, -0.069] | 0.170 | 0.307 | ~600 | - |

Slot 5, the same 200 rows merged blind, incumbent re-run on them afterwards so
the store keeps its own text:

| reconciler | subj | subj@12 | rows/min |
|---|---|---|---|
| `qwen3-vl` (incumbent, 6 in flight) | **0.487** | **0.444** | 117.3 |
| `qwen3.8-27b` IQ2_XS (1 in flight) | 0.487 | 0.365 | 22.9 |
| `spark-x2.5-4b` Q8_0 (1 in flight) | 0.381 | 0.259 | 82.4 |

Slot 7, `pad verify ... -n 200`, true subject against one stolen from another
image:

| scorer | AUC | 95% CI | pairs | decided |
|---|---|---|---|---|
| `cosine` (incumbent) | **0.8966** | [0.868, 0.923] | 200 | 1.000 |
| `cosine:siglip2` | 0.8917 | [0.863, 0.919] | 200 | 1.000 |
| `locate` (LocateAnything-3B presence) | 0.5025 | [0.500, 0.507] | 200 | **0.005** |
| `locate:area` | 0.5005 | [0.453, 0.547] | 200 | 0.875 |

### The five readings

**WeMM-Embedding-2B loses at slot 1, and the *reason* the ledger gave for
doubting it was wrong.** The entry priced it at "~5-7x so400m's per-image
cost"; measured on the same 500 images through the same batched path it is
**1.55x** (19.5 against 30.1 img/s), which would have been affordable - and
that is its *slow* path, since neither `causal_conv1d` nor
`flash-linear-attention` is installed and this is a hybrid-attention model
that says so on load, so 1.55x is a ceiling on its cost, not a floor. What
kills it is the score. Paired over items by `probes/embgate.py` (fp32 on the
E-cores, which reproduces the GPU run to a point - 0.186/0.130 against
0.188/0.128): **-0.056 [-0.090, -0.024] on pixelgpt**, an interval clear of
zero, and **-0.006 [-0.058, +0.045] on the asset set**, a tie with a
half-width of 0.05. It is beaten where the set is large enough to say so and
level where it is not. The concatenation is § 2b's shape for the third time -
**0.909 on assets (+0.026 [-0.019, +0.071]) and 0.166 on pixelgpt
(-0.020 [-0.048, +0.008]), i.e. never better than `siglip2` alone by more than
noise on one set and worse on the other** - so it is not a stack worth a
second corpus pass either. A VLM embedder needed two functions rather than a
branch: `embed.ADAPTERS` wraps the image in a chat template and reads
`.embedding()`, and everything else - the threaded prefetch, the nearest-
neighbour upscale, the bench - is the same code the incumbents run.

**Eagle2.5-8B is a tie pooled and a size flip underneath.** -0.011 pooled with
a minimum detectable difference of +-0.069 at these n, so pooled it says
nothing; inside the bands both intervals exclude zero. Below 32px it is
**0.341 against `qwen3-vl`'s 0.227 and `florence2`'s 0.170** - the slice where
the corpus's own captioner ranking is size-conditional, and where the whole
open question has been since § 2d. Above 32px it is -0.119 [-0.208, -0.030].
Cost: 67.7 img/min at 89% util and 178 W - saturating, not stalled - which is
299 h over the corpus and **10.0 h over the 40,498 rows that are actually
below 32px (3.3%)**. Two things it arrives with: NSCLv1, research/
non-commercial only, and it **cannot share this venv**.

**It took a sidecar venv to run at all, and that is a finding about the
checkpoint, not about us.** `nvidia/Eagle2.5-8B` is written against
transformers 4.57.1 and breaks four ways on 5.17: its `auto_map` names only
`AutoModel` (the ITT factory does not know its config); its own code pins the
SigLIP tower to `flash_attention_2` in the line that builds it, and flash-attn
publishes an sdist only; it never calls `post_init()`, so the loader finds no
`all_tied_weights_keys`; and its image processor imports
`DefaultFastImageProcessorKwargs`, which transformers 5 renamed to
`ImagesKwargs`. The first three are three lines in `caption.eagle`; the fourth
is not reachable from outside the import (the alias is set and the from-import
still misses it), so the model runs in `.venv-eagle` - `python -m venv` plus
`transformers==4.57.1`, with a `.pth` pointing at the main venv's
site-packages, so torch and everything else is shared and only transformers is
shadowed. `.venv-eagle/bin/python -m pad bench caption eagle2.5-8b --set opus`
is the whole invocation.

**One bug this found is not Eagle's.** `caption._hf_chat` decoded
`out[0][input_len:]`, and a remote-code `generate` may return **only** the
completion - Eagle's does. Every caption came back `''`, which reads exactly
like a model that captions nothing. Fixed in the function: slice only when the
output is longer than the prompt.

**Qwen3.8-27B-GSQ-RCO at IQ2_XS fits, stays coherent, and is the worst of the
three at both jobs it was proposed for.** 11.3 GB with the BF16 mmproj at
`-ngl 99 -c 8192`, all on the card, and the captions are well-formed English
("A snowflake. The image is a front-facing, pixel-art rendering dominated by
light cyan and black...") - so this is not a quantisation casualty. It is
-0.101 [-0.175, -0.026] behind an 8B at captioning and **0.365 against 0.444**
at merging, at a fifth of the merge rate. The corpus's size lesson holds on the
model axis too: the biggest model on the list is behind the smallest at the
job the smallest already does.

**Spark-X2.5-4B was never blocked.** The ledger says "blocked on `spark2_5` in
upstream llama.cpp"; that arch landed **2026-09-06** and § 14cc's `build-new`
(e5a8d43, 2026-09-10) already contains it - 39 hits for the string in
`libllama.so`. A fourth build of the same commit was started before that was
checked and thrown away: **40 minutes for a directory that already existed**,
which is what `docs/measured/README.md` is for. The model then serves and answers, and
loses: 0.259 subj@12 at the merge against the incumbent's 0.444, and 0.381
against 0.487 unbudgeted, so the gap is not the "The image is a..." preamble
alone. It is a reasoning model - with `enable_thinking` unset it puts the whole
answer in `reasoning_content` and returns empty `content` - and `attrs.ask`
already sends that switch, which is the only reason this measured anything.

**LocateAnything-3B is SAM3's result again, harder.** It returns a box for
**100% of true prompts and 99.5% of false ones**, mean area 0.51 of the image,
so its presence signal separates 0.005 of the pairs: AUC 0.5025 against the
whole-image cosine's 0.8966 on the same rows. Localisation carries nothing on
sprites - third instrument, same answer - and this one does not even carry
abstention. It shares Eagle's environment problem (it overrides
`_check_and_adjust_attn_implementation`, whose signature changed in
transformers 5) and ran in the same sidecar. 59.9 calls/min at 93% util, and
one verified tag is two calls.

### What was added to run this, and what it is worth afterwards

* `embed.ADAPTERS` - a challenger whose vector is not a dual tower's
  `get_image_features` registers a prep and a forward, and runs under the same
  prefetch. Two functions, no branch in `image_batches`.
* `caption.gguf` + `probes/serve-gguf.sh` - a GGUF challenger is served on
  :8099 by a llama-server the bench starts, so scoring one does **not** restart
  the llama-swap entry three live stages share.
* `pad bench` now prints **the rate and the card beside every score**
  (`bench.card`, `bench.rate`), because a score with no per-image cost cannot
  be acted on and a rate with no utilisation is not a measurement (§ 14f).
* `probes/capgate.py` - paired bootstrap of subj@12 against the incumbent, the
  minimum detectable difference at that n, and the split at 32px. It is what
  turned "Eagle ties" into "Eagle wins one band and loses the other".
* `probes/embgate.py` - the same, one slot up, over items.
* `verify.replay` - the SAM3 json-replay generalised, so `locate` and
  `locate:area` cost nothing to re-rank.

Four packages were installed for the candidates' own remote code and are
deliberately **not** in `pyproject.toml`, so `uv sync` drops them again:
`uv pip install decord requests` (Eagle's processor imports them, and
transformers checks the imports statically before it loads a line) and
`uv pip install opencv-python-headless lmdb` (LocateAnything's). Nothing in
`pad/` imports any of them.
