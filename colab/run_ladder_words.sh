#!/bin/bash
# On the Colab VM, detached after stage.sh (hf_ctl.py with PAD_RUN=run_ladder_words.sh): does the remasking sampler
# make the words model's free draws follow their captions? run2's best.pt (3960 train-min) drew follow top5 .070
# against the reals' .859 at the eval's sampler. The CPU bench (32 rows, doc 43) put rm2 (128 pixel steps, each
# early pixel redrawn about twice) ahead of that sampler on the caption match, and asked for the full bench before
# the gain is quoted. Two L0 rungs on the 256-row bench, paired by row: the eval's sampler first (~12 min on a T4),
# then rm2 (~4x the passes). No training; the runtime stops at END.
set -uo pipefail
B=${B:-/content}
D=${D:-$B/drive/MyDrive/PixelArtDatastore}
W=$D/runs/one3_pyr13_colab/words
L=$B/run.log
R=pad/gen/recipes/one3_words.toml
DRAW="ps=2,tend=0.6,pclock=1,asteps=16,carry=0,cfg=2"  # the words run's eval sampler
CK=$W/run2/best.pt
ph(){ echo "[$(date -Is)] $*" >> $L; }
until grep -q DONE $B/stage.log; do sleep 10; done
cd ${REPO:-$B/PixelArtDatastore}
export HF_HUB_CACHE=$B/hf HF_HUB_OFFLINE=1 PAD_STORE=$B/store
PY=${PY:-python}
X=(${X:-})  # extra --set flags for a dry run
OUT=$W/run2/ladder
mkdir -p $OUT/logs
(while sleep 300; do cp $B/*.log $B/gpu.csv $OUT/logs/ 2>/dev/null; done) &  # a reclaimed VM keeps its logs
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used,clocks.sm --format=csv,noheader -l 15 \
    > $B/gpu.csv 2>/dev/null &
for arm in "s32:$DRAW" "rm2:$DRAW,steps=128,remask=2"; do
    name=${arm%%:*}; spec=${arm#*:}
    $PY probes/palette/one3_ladder.py $CK --out $OUT/$name --recipe $R ${X[*]} --spec "$spec" --rungs L0 \
        >> $B/main.log 2>&1
    ph "ladder $name rc=$?"
done
$PY probes/palette/one3_ladder.py --pair $OUT/s32 $OUT/rm2 >> $B/main.log 2>&1
cp $B/*.log $B/gpu.csv $OUT/logs/ 2>/dev/null
ph END
