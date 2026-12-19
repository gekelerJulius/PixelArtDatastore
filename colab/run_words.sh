#!/bin/bash
# On the Colab VM, detached after stage.sh (hf_ctl.py with PAD_RUN=run_words.sh): one3_words (todo 222 B), forked from
# one3_pyr13's lr_x04_taste at its end. The parent grown into the words recipe (one3_grow: the word tensors at their
# fork init, so it reads as the parent's no-caption path; probes/palette/one3_words_fork.py checked it), then each leg
# FH train-hours at the x04 winner's LR, the last quarter of them annealed to 0 (rule 50), draw evals at cfg 2 every
# EVERY train-min on the caption path alone. A reclaimed VM resumes OUT from its synced last.pt.
set -uo pipefail
B=${B:-/content}
D=${D:-$B/drive/MyDrive/PixelArtDatastore}
O=$D/runs/one3_pyr13_colab
W=$O/words
OUT=$W/run3  # this leg's folder (step 2), its logs in OUT/logs
L=$B/run.log
R=pad/gen/recipes/one3_words.toml
DRAW="ps=2,tend=0.6,pclock=1,asteps=16,carry=0,cfg=2"
FH=${FH:-6}; EVERY=${EVERY:-120}; LR=${LR:-1.2e-4}
ph(){ echo "[$(date -Is)] $*" >> $L; }
until grep -q DONE $B/stage.log; do sleep 10; done
cd ${REPO:-$B/PixelArtDatastore}
export HF_HUB_CACHE=$B/hf HF_HUB_OFFLINE=1 PAD_STORE=$B/store
PY=${PY:-python}
X=(${X:-})  # extra --set flags for a dry run
mkdir -p $OUT
(while sleep 300; do mkdir -p $OUT/logs; cp $B/*.log $B/gpu.csv $OUT/logs/ 2>/dev/null; done) &  # a reclaimed VM keeps its logs
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used,clocks.sm --format=csv,noheader -l 15 \
    > $B/gpu.csv 2>/dev/null &
# the caption cache (scratchpad/v3/caps.npz) need not be here yet: hf_ctl.py's PAD_KEEP swaps in each merge, which
# the run reads again, and a row the captioner has not reached trains on its tags alone (Data.words_pool)
# 1. grow, once: the parent's end with the word tensors added
P=$O/lr_x04_taste/last.pt
[ -f $W/grown.pt ] || { $PY probes/palette/one3_grow.py $P $B/wgrown.pt --old pad/gen/recipes/one3_pyr13.toml \
    --recipe $R ${X[*]} >> $L 2>&1 && cp $B/wgrown.pt $W/grown.pt; } || { ph "grow failed"; exit 1; }
# 2. the leg: run3 forks run2's best.pt (its 3960 eval, the last and best), the recipe now with train.pal_area 0.5
# (half the palette's term by each slot's pixels: the palette read the sentence slowly, todo 222), on the merge of captioning jobs 0-2 (77% of the windows; owner: "77% is good"), job 3's merge
# swapped in under it by PAD_KEEP. A reclaimed VM resumes run3's own last.pt (--init only forks when OUT has none)
INIT=$W/run2/best.pt
# train time goes on from the init's (H0), so --hours is H0 + FH and the decay share is FH's last quarter
H0=$($PY -c "import torch; print(torch.load('$INIT', map_location='cpu', weights_only=False)['t'] / 3600)")
HN=$($PY -c "print($H0 + $FH)"); DEC=$($PY -c "print(0.25 * $FH / ($H0 + $FH))")
ph "words fork: $FH train-h from ${H0} h at lr $LR, decay $DEC"
C=--compile
for k in 1 2; do
    $PY -m pad.gen.one3 $R ${X[*]} --out $OUT --init $INIT --no-fork-eval --hours $HN --fit $C \
        --set train.lr=$LR --set train.decay=$DEC --draw "$DRAW" --eval-every $EVERY >> $B/main.log 2>&1
    rc=$?; ph "main rc=$rc ($C)"
    [ $rc = 0 ] && break
    grep -qiE "triton|inductor|compile" $B/main.log && C="" || break  # a card torch.compile refuses: eager
done
mkdir -p $OUT/logs; cp $B/*.log $B/gpu.csv $OUT/logs/ 2>/dev/null
ph END
