#!/bin/bash
# On the Colab VM, detached after stage.sh: pyr13 grown from pyr8, fork evals at cfg 1 and 2, a 30 train-min LR test
# (x1 against x0.4, held CE on the raw weights), then the winner resumed as the main run (constant LR, then the last
# quarter of --hours annealed linearly to 0 by rule 50; evals at cfg 2).
# Each phase leaves a line in /content/run.log. Every run folder is on Drive, or with D=/content/mirror under
# colab/hf_ctl.py, which syncs it to Hugging Face, so a cut session loses at most one save interval (PAD_SAVE_S).
set -uo pipefail
B=${B:-/content}  # the VM's root; a local dry run points it elsewhere
D=${D:-$B/drive/MyDrive/PixelArtDatastore}
O=$D/runs/one3_pyr13_colab
L=$B/run.log
R=pad/gen/recipes/one3_pyr13.toml
DRAW="ps=2,tend=0.6,pclock=1,asteps=16,carry=0"
ph(){ echo "[$(date -Is)] $*" >> $L; }
until grep -q DONE $B/stage.log; do sleep 10; done
cd ${REPO:-$B/PixelArtDatastore}
export HF_HUB_CACHE=$B/hf HF_HUB_OFFLINE=1 PAD_STORE=$B/store
PY=${PY:-python}
X=(${X:-})  # extra --set flags for a dry run
mkdir -p $O
(while sleep 300; do mkdir -p $O/logs; cp $B/*.log $B/gpu.csv $O/logs/ 2>/dev/null; done) &  # a reclaimed VM keeps its logs
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used,clocks.sm --format=csv,noheader -l 15 \
    > $B/gpu.csv 2>/dev/null &
T="$PY -m pad.gen.one3 $R --set train.decay=${DECAY:-0.25} ${X[*]}"
# 1. grow
[ -f $O/grown.pt ] || { $PY probes/palette/one3_grow.py $B/pyr8_last.pt $B/grown.pt \
    --old pad/gen/recipes/one3_pyr8.toml --recipe $R ${X[*]} >> $L 2>&1 && cp $B/grown.pt $O/grown.pt; } || \
    { ph "grow failed"; exit 1; }
[ -f $B/grown.pt ] || cp $O/grown.pt $B/grown.pt
H0=$($PY -c "import torch; print(torch.load('$B/grown.pt', map_location='cpu', weights_only=False)['t'] / 3600)")
ph "grown, t0 ${H0} h"
# 2. fork evals: what guidance does on the same weights (cfg 1 links back to pyr8's history)
for c in ${CFGS-1 2}; do
    grep -q "\"tag\": \"cfg$c\"" $O/evals/metrics.jsonl 2>/dev/null && continue
    $T --out $O/evals --eval-only $B/grown.pt --tag cfg$c --draw "$DRAW,cfg=$c" >> $B/evals.log 2>&1
    ph "eval cfg$c rc=$?"
done
# 3. the LR test: same batches (seeded by step), eager, 30 train-min each. Its winner is kept in OUT/lr_winner: the
# main run resumes in the winner's folder, so its metrics no longer show the test's end on a later session
if [ -s $O/lr_winner ]; then W=$(cat $O/lr_winner); else
HL=$($PY -c "print($H0 + ${LRH:-0.5})")
for a in "x1 3e-4" "x04 1.2e-4"; do
    set -- $a
    $T --out $O/lr_$1 --init $B/grown.pt --hours $HL --held-only --fit --set train.lr=$2 >> $B/lr_$1.log 2>&1
    ph "lr_$1 rc=$?"
done
W=$($PY - $O <<'PY'
import json, sys
r = {}
for a in ("x1", "x04"):
    rows = [json.loads(l) for l in open(f"{sys.argv[1]}/lr_{a}/metrics.jsonl")]
    m = rows[-1]["metrics"]
    r[a] = m["raw_held_pix_ce"] + m["raw_held_sparse_ce"]
print(min(r, key=r.get))
PY
)
[ -n "$W" ] || { ph "LR test gave no winner"; exit 1; }  # both arms failed: don't start the main run
echo $W > $O/lr_winner; fi
LR=$([ "$W" = x04 ] && echo 1.2e-4 || echo 3e-4)
ph "LR test winner $W (lr $LR)"
# 4. the main run: the winner's folder resumed with draw evals at cfg 2, compiled if the card takes it
# The decay tail is a fork, since a resume refuses a recipe change: lr_W_tail starts from lr_W's last.pt (step and
# train time carried, so the anneal still begins at 3/4 of --hours) and resumes in its own folder after that
M=$O/lr_$W; INIT=()
if [ "${DECAY:-0.25}" != 0.0 ]; then M=${M}_tail; INIT=(--init $O/lr_$W/last.pt --no-fork-eval); fi
# 5. the quality anneal (owner 2026-12-16): the tail forked at its decay start, OUT/taste_fork holding "TILT CUT [TS]":
# the share of each batch drawn from rows whose own image scores taste >= CUT (Train.taste_tilt, Data.tilt), and TS the
# caption share (Train.text_share; owner: 0.75, captions are the deploy input, the image vector a stand-in). The marker
# sits in the run folder, so a VM brought up after a reclaim resumes the fork, not the tail
if [ -s $O/taste_fork ]; then
    read TILT CUT TS < $O/taste_fork
    INIT=(--init $M/last.pt --no-fork-eval); M=$O/lr_${W}_taste
    MAINX="${MAINX:-} --set train.taste_tilt=$TILT --set train.taste_cut=${CUT:-3.0}"
    [ -n "${TS:-}" ] && MAINX="$MAINX --set train.text_share=$TS"
fi
# 5a. the oracle ladder (todo/221, owner 2026-12-16), asked for by OUT/ladder_go: before the fork trains, on the
# tail's last.pt (the checkpoint the fork starts from). A rung already in OUT/ladder/rungs.jsonl is skipped, so a cut VM
# resumes it; two tries at most, so a ladder that fails never holds the run
LCK=$O/lr_${W}_tail/last.pt; LT=$(cat $O/ladder/tries 2>/dev/null || echo 0)
if [ -e $O/ladder_go ] && [ ! -e $O/ladder/done ] && [ -s $LCK ] && [ $LT -lt 2 ]; then
    mkdir -p $O/ladder; echo $((LT + 1)) > $O/ladder/tries
    ph "ladder on $LCK (try $((LT + 1)))"
    $PY probes/palette/one3_ladder.py $LCK --out $O/ladder --recipe $R ${X[*]} --spec "$DRAW,cfg=2" >> $B/ladder.log 2>&1
    ph "ladder rc=$?"
fi
# 5b. the refork (todo/221): OUT/fork2 holds extra --set flags for the rest of the run, chosen by the ladder. The
# fork's last.pt forks into its own folder (a resume refuses a recipe change), and a VM brought up after a reclaim
# resumes that folder, since --init only acts while the folder has no last.pt
if [ -s $O/fork2 ]; then
    INIT=(--init $M/last.pt --no-fork-eval); M=${M}2
    MAINX="${MAINX:-} $(cat $O/fork2)"
fi
C=--compile
for k in 1 2; do
    $T --out $M ${INIT[*]} --hours ${MAINH:-60} --fit $C --set train.lr=$LR --draw "$DRAW,cfg=2" \
        --eval-every ${EVERY:-180} ${MAINX:-} >> $B/main.log 2>&1
    rc=$?; ph "main rc=$rc ($C)"
    [ $rc = 0 ] && break
    grep -qiE "triton|inductor|compile" $B/main.log && C="" || break  # a card torch.compile refuses: eager
done
# 6. the front-only contrastive A/B (owner 2026-12-16), OUT/ab_front holding "WEIGHT MARGIN [HOURS LR]": two forks of
# the finished run's last.pt on the same batches (seeded by step), each annealed again from LR to 0 over HOURS of train
# time: ab_base as the run ended, ab_front with the contrastive term on the draw's first state only (Train.
# contrast_front; probes/palette/one3_front_gap.py read the gap it pushes). Then each arm's draws at seeds 0, 1 and 2
if [ -s $O/ab_front ]; then
    read AW AM AH ALR < $O/ab_front; AH=${AH:-1.5}; ALR=${ALR:-3e-5}
    H1=$($PY -c "import torch; print(torch.load('$M/last.pt', map_location='cpu', weights_only=False)['t'] / 3600)")
    HN=$($PY -c "print($H1 + $AH)"); DEC=$($PY -c "print($AH / ($H1 + $AH))")  # the decay spans the fork alone
    ph "ab_front: weight $AW margin $AM, $AH h each from ${H1} h at lr $ALR"
    for arm in base front; do
        AX=""; [ $arm = front ] && AX="--set train.contrast=$AW --set train.contrast_m=$AM --set train.contrast_front=1"
        $PY -m pad.gen.one3 $R ${X[*]} --out $O/ab_$arm --init $M/last.pt --no-fork-eval --hours $HN --fit $C \
            --set train.lr=$ALR --set train.decay=$DEC --draw "$DRAW,cfg=2" --eval-every 1000 ${MAINX:-} $AX \
            >> $B/ab.log 2>&1
        ph "ab_$arm rc=$?"
        grep -q "\"tag\": \"ab_${arm}_s2\"" $O/ab_evals/metrics.jsonl 2>/dev/null && continue
        $PY -m pad.gen.one3 $R ${X[*]} --out $O/ab_evals --eval-only $O/ab_$arm/last.pt --seeds 0,1,2 \
            --tag ab_$arm --draw "$DRAW,cfg=2" ${MAINX:-} $AX >> $B/ab.log 2>&1
        ph "ab_$arm evals rc=$?"
    done
fi
mkdir -p $O/logs; cp $B/*.log $B/gpu.csv $O/logs/ 2>/dev/null
ph END
