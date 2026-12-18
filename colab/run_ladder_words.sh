#!/bin/bash
# On the Colab VM, detached after stage.sh (hf_ctl.py with PAD_RUN=run_ladder_words.sh): where does the words model
# lose its caption? run2's best.pt (3960 train-min) drew follow top5 .070 against the reals' .859 on the sentence.
# For one3_pyr13 the real plan and palette (L5) bought no follow (todo 221: .087 against L0's .079, reals .438), and
# remasking (rm2) none on top at 252 rows (.091). The words model reads a sentence instead of a vector, so its first
# two rungs at the eval's sampler, paired by row: L0 (the free draw, ~12 min on a T4) and L5. Then rm2's L0 (~4x
# the passes), if the compute units last. No training; the runtime stops at END.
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
for arm in "s32:L0,L5:$DRAW" "rm2:L0:$DRAW,steps=128,remask=2"; do
    IFS=: read -r name rungs spec <<< "$arm"
    $PY probes/palette/one3_ladder.py $CK --out $OUT/$name --recipe $R ${X[*]} --spec "$spec" --rungs $rungs \
        >> $B/main.log 2>&1
    ph "ladder $name rc=$?"
done
$PY probes/palette/one3_ladder.py --pair $OUT/s32 $OUT/rm2 >> $B/main.log 2>&1
cp $B/*.log $B/gpu.csv $OUT/logs/ 2>/dev/null
ph END
