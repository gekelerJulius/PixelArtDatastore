#!/bin/bash
# The 24-block deep run on the home card (todo 222 part 2), from the repo root:
#   colab/home_deep.sh [FH]     prepare and queue it: FH train-hours past run4's end (default 12)
#   STORE_CAPS=qwen3-vl colab/home_deep.sh [FH]     the same, the whole rows the Kaggle captioner has not reached
#                               given the home store's caption by those models, in priority order (comma-separated;
#                               probes/palette/v3_store_caps.py: read its stats first, docs: todo 222 part 3)
#   colab/home_deep.sh train HN DEC     the card job itself, as the queue runs it
# prepare: checks the box, brings HF's data v3, caption cache and run4's end home (colab/home_fetch.py), grows the
# 24-block net on CPU (probes/palette/one3_grow.py: new blocks start as the identity), and queues three jobs on the
# card queue (pad/gen/jobs.py), which stops the pipeline for them and restarts it when the card is free again:
#   words_deep_a     the first 2 train-h at constant LR: the kill gate's span
#   words_deep_b     on to H0+FH, the last quarter annealed to 0 (rule 50); queued after a, and gated on a's last
#                    10-minute held probe (probe.jsonl's held) below 2.315: the annealed parent's own level, where the
#                    12-block net at this LR sat at 2.33. The LR is a function of train time over --hours, so a then b
#                    is the one run, b's --hours just the longer
#   words_deep_sync  CPU: mirrors the run folder to pad-runs (colab/home_sync.py) until both have ended
# The queue resumes a stopped or crashed job from its last.pt (`python -m pad.gen.jobs retry NAME`).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
W=scratchpad/one3_words_deep; OUT=$W/run
R=pad/gen/recipes/one3_words_deep.toml
DRAW="ps=2,tend=0.6,pclock=1,asteps=16,carry=0,cfg=2"
GATE_H=2; GATE_MAX=2.315
unset PYTHONPATH  # a ROS plugin dies with it (CLAUDE.md)

if [ "${1:-}" = train ]; then  # HN DEC; a card torch.compile refuses falls back to eager once, as run_words.sh does
    set +e +o pipefail  # the trainer's rc is read below, not left to end the script
    C=--compile
    for k in 1 2; do
        $PY -m pad.gen.one3 $R --out $OUT --init $W/grown.pt --no-fork-eval --hours "$2" --fit $C \
            --set train.lr=1.2e-4 --set train.decay="$3" --draw "$DRAW" --eval-every 120 2>&1 | tee $W/main_$k.log
        rc=${PIPESTATUS[0]}; [ $rc = 0 ] && exit 0
        grep -qiE "triton|inductor|compile" $W/main_$k.log && C="" || exit $rc
    done
    exit $rc
fi

FH=${1:-12}
die(){ echo "home_deep: $*" >&2; exit 1; }
[ -x $PY ] || die "no .venv here: run from the repo checkout (uv sync)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || die "no card: nvidia-smi failed"
$PY -c "from huggingface_hub import get_token; assert get_token()" 2>/dev/null ||
    die "no Hugging Face login: run 'hf auth login' (a write token: the sync uploads to pad-runs)"
mkdir -p $W logs
echo "== data and checkpoint from HF (hashes ~60 GB of data v3 first, about a minute; fetches only what differs)"
$PY colab/home_fetch.py --ckpt one3_pyr13_colab/words/run4/last.pt --to $W/run4_last.pt
if [ -n "${STORE_CAPS:-}" ]; then
    echo "== caps.npz: HF's captions plus the store's ($STORE_CAPS) on uncaptioned whole rows"
    PYTHONPATH=. $PY probes/palette/v3_store_caps.py merge --data scratchpad/v3 --caps scratchpad/v3/caps_hf.npz \
        --models "$STORE_CAPS" --out scratchpad/v3/caps.npz
else
    echo "== caps.npz: HF's captions as they are"
    cp scratchpad/v3/caps_hf.npz scratchpad/v3/caps.npz.part && mv scratchpad/v3/caps.npz.part scratchpad/v3/caps.npz
fi
if [ ! -f $W/grown.pt ]; then
    echo "== growing 12 -> 24 blocks on CPU"
    CUDA_VISIBLE_DEVICES= taskset -c 8-19 $PY probes/palette/one3_grow.py $W/run4_last.pt $W/grown.pt.tmp \
        --old pad/gen/recipes/one3_words.toml --recipe $R
    mv $W/grown.pt.tmp $W/grown.pt
fi
read -r STEP H0 < <($PY -c "import torch; c = torch.load('$W/grown.pt', map_location='cpu', weights_only=False);
print(c['step'], c['t'] / 3600)")
[ "$STEP" = 227074 ] || die "grown.pt is at step $STEP, not run4's end (227074)"
read -r HA HN DEC EST < <($PY -c "h0, fh = $H0, $FH
print(h0 + $GATE_H, h0 + fh, 0.25 * fh / (h0 + fh), round((fh - $GATE_H) * 70))")
echo "== queue: from ${H0} train-h, gate at ${HA}, end at ${HN}, decay share ${DEC}"
Q=$W/specs; mkdir -p $Q
cat > $Q/a.toml <<EOF
name = "words_deep_a"
cmd = "colab/home_deep.sh train $HA 0"
lane = "gpu"
priority = 50
out = "$OUT"
preemptible = true
est_min = $((GATE_H * 60 + 30))
note = "todo 222 part 2: the deep trunk's first $GATE_H train-h at constant LR, the kill gate's span"
EOF
cat > $Q/b.toml <<EOF
name = "words_deep_b"
cmd = "colab/home_deep.sh train $HN $DEC"
lane = "gpu"
priority = 50
out = "$OUT"
preemptible = true
after = ["words_deep_a"]
gates = [{metrics = "$OUT/probe.jsonl", key = "held", max = $GATE_MAX}]
est_min = $EST
note = "todo 222 part 2: on to $FH train-h past run4, the last quarter annealed; runs only if the gate held"
EOF
cat > $Q/sync.toml <<EOF
name = "words_deep_sync"
cmd = "$PY colab/home_sync.py $OUT words/deep --until words_deep_a words_deep_b"
lane = "cpu"
mem_gb = 2
note = "mirrors $OUT to pad-runs one3_pyr13_colab/words/deep for the cloud session"
EOF
for s in a b sync; do $PY -m pad.gen.jobs add $Q/$s.toml; done
$PY -m pad.gen.jobs start
$PY -m pad.gen.jobs ls
cat <<EOF

Queued. Follow it with:
  tail -f scratchpad/jobs/events.log                        # starts, evals, the gate, the end
  tail -f logs/pad-job-words_deep_a.log                     # the trainer (then words_deep_b)
  tail -f $OUT/probe.jsonl                                  # the held CE every 10 train-min
Stop it (saves last.pt first): .venv/bin/python -m pad.gen.jobs hold words_deep_b   (or _a)
EOF
