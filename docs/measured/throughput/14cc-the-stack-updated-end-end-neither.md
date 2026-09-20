# § 14cc. The stack was updated end to end, and neither half paid: llama.cpp is 2.7% slower, the venv is flat (2026-09-10)


Two upgrades priced on the same card window, both with a fallback kept: 76
commits of llama.cpp, and every Python dependency to its newest release.

**The serving build was never the 299-behind one.** `git rev-list --count` in
`/home/juli/llama.cpp` says 299 because that repo was retired at § 14q;
`scripts/llama-server-logged.sh` has pointed at `/home/juli/llama.cpp-head`
since, which was 427291b and **76** behind. It also already carries the
`qwen3.8` arch — `qwen-heavy` serves a Qwen3.8-27B with an mmproj today — so
nothing was blocked on a rebuild for architecture support.

**The rebuild is a regression.** `build-new` at e5a8d43 (build 376) against
`build` at 427291b (build 300), same flags, 300 rows of `pad attrs` each
through a hand-started `llama-server` on 8091 with the config's own qwen3-vl
flags (`-ngl 99 -np 6 --kv-unified -c 12288 --cache-ram 0`, `taskset -c 0-7`):

| | prompt t/s (median) | gen t/s (median) | wall |
|---|---|---|---|
| 427291b | 2772.6 | **26.44** | 300 rows in 124s = 145.2 rows/min |
| e5a8d43 | 2755.5 | **25.72** | 300 rows in 131s = 137.4 rows/min |

Generation is **-2.7% [-4.3%, -0.8%]**, bootstrapped over the 300 per-request
`print_timing` lines, and the CI excludes zero. The wall-clock gap is larger
than that because the two draws differ in prompt length (median 394 vs 420
tokens), so it is read within bands instead: **-3.2% in 350-450 tokens**, which
is 75% of attrs traffic, and +0.8% in the 600+ tail, where n is 50.

So the live binary stays 427291b. `build-new` is left in place, built and
tested, because the switch is one line in the wrapper the day an architecture
we want lands upstream — and because a rebuild is 40 minutes that nobody should
pay twice. The only build failure was the optional web-UI tarball (`dist.tar.gz
from b376`), which the API path does not use.

**The dependency upgrade is free and it is also nothing.** torch 2.13.0 ->
2.14.0, transformers 5.15.1 -> 5.17.0, triton 3.7.1 -> 3.8.0, torchvision,
accelerate, timm, huggingface-hub, numpy and the whole `nvidia-*` set. 184
offline tests pass. `probes/embedrate.py`, two runs per stack:

| stack | `embed-image` | full re-embed |
|---|---|---|
| torch 2.13.0 / transformers 5.15.1 | 56.9, 56.7 img/s | 5.79 h |
| torch 2.14.0 / transformers 5.17.0 | 57.1, 57.0 img/s | 5.76 h |

**+0.4%, against a within-stack spread of 0.2%** — three minutes off a 5.8-hour
pass, i.e. nothing, and a seventh of what a *wrong* llama-swap flag was worth on
the caption server on this same scale (85 -> 200 img/min, § 14f). The card sat
at 88% and 173-174 W in every run, so this is a rate with its utilisation
beside it and not a hidden CPU stall. The first reading of the old stack was
56.1 and it was the cold one; two runs per stack is what made the 1.8% it
implied disappear.

The upgrade is kept anyway, because it is **vector-identical**, which is the
only thing that could have made it expensive. `probes/depshift.py` re-encodes
256 corpus images through SigLIP2 on each stack and compares:
**min cosine 1.000000** over 256 images, p50 1.000000. Had it moved, five
thresholds calibrated on `emb_image` (`notpix`, `dupes`, the outlier scores,
sheetness, `align.GATE`) would have moved with it, silently, with no error
anywhere — which is why that probe runs before the decision and not after.

Fallbacks, both kept: `/home/juli/llama.cpp-head/build` is the live 427291b
build (its `RUNPATH` is an absolute path into `build/bin`, so a *copy* of that
directory is not a fallback — it would load whatever libraries end up at the
original path, and one was made and deleted for exactly that reason), and
`/home/juli/.venv-pad-bak-torch213` is a working torch-2.13 venv that runs
in place (`/home/juli/.venv-pad-bak-torch213/bin/python probes/embedrate.py`)
without being moved back over `.venv`.
