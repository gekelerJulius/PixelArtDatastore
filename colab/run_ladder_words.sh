#!/bin/bash
# On the Colab VM, detached after stage.sh (hf_ctl.py with PAD_RUN=run_ladder_words.sh): where does the words model
# lose its caption? run2's best.pt (3960 train-min) drew follow top5 .070 against the reals' .859 on the sentence.
# For one3_pyr13 the real plan and palette (L5) bought no follow (todo 221: .087 against L0's .079, reals .438), and
# remasking (rm2) none on top at 252 rows (.091). The words model reads a sentence instead of a vector, so its first
# rungs at the eval's sampler, paired by row: L0 (the free draw, ~14 min on a T4), L5 and L4 (real plan, drawn
# palette); L2 and L3 follow only if L4 is material. rm2's L0 ran second at first and was swapped for L4 once L5
# read material (2026-12-18, todo 222). CK (default run3's best.pt, its 4320 end: did train.pal_area close the
# palette's share?) and its OUT beside it. No training; the runtime stops at END.
set -uo pipefail
B=${B:-/content}
D=${D:-$B/drive/MyDrive/PixelArtDatastore}
W=$D/runs/one3_pyr13_colab/words
L=$B/run.log
R=pad/gen/recipes/one3_words.toml
DRAW="ps=2,tend=0.6,pclock=1,asteps=16,carry=0,cfg=2"  # the words run's eval sampler
CK=${CK:-$W/run3/best.pt}
ph(){ echo "[$(date -Is)] $*" >> $L; }
until grep -q DONE $B/stage.log; do sleep 10; done
cd ${REPO:-$B/PixelArtDatastore}
export HF_HUB_CACHE=$B/hf HF_HUB_OFFLINE=1 PAD_STORE=$B/store
PY=${PY:-python}
X=(${X:-})  # extra --set flags for a dry run
OUT=$(dirname $CK)/ladder
mkdir -p $OUT/logs
(while sleep 300; do cp $B/*.log $B/gpu.csv $OUT/logs/ 2>/dev/null; done) &  # a reclaimed VM keeps its logs
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used,clocks.sm --format=csv,noheader -l 15 \
    > $B/gpu.csv 2>/dev/null &
$PY probes/palette/one3_ladder.py $CK --out $OUT/s32 --recipe $R ${X[*]} --spec "$DRAW" --rungs L0,L5,L4 --search 0 \
    >> $B/main.log 2>&1
ph "ladder s32 rc=$?"
cp $B/*.log $B/gpu.csv $OUT/logs/ 2>/dev/null
ph END
