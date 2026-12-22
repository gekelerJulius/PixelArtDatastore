#!/bin/bash
# On a Colab VM after stage.sh (hf_ctl.py), or in a Kaggle session (kg_ctl.py), with PAD_RUN=run_words.sh: a leg of
# one3_words (todo 222 B). The first leg (run) forked one3_pyr13's lr_x04_taste at its end, grown into the words recipe
# (one3_grow: the word tensors at their fork init, so it reads as the parent's no-caption path;
# probes/palette/one3_words_fork.py checked it). Each leg after forks the last one's checkpoint (INIT) into its own
# folder (LEG) for FH train-hours at the x04 winner's LR, the last quarter of them annealed to 0 (rule 50), draw evals
# at cfg 2 every EVERY train-min on the caption path alone. A reclaimed VM resumes LEG from its synced last.pt.
set -uo pipefail
B=${B:-/content}
D=${D:-$B/drive/MyDrive/PixelArtDatastore}
O=$D/runs/one3_pyr13_colab
W=$O/words
OUT=$W/${LEG:-run4}  # this leg's folder, its logs in OUT/logs
L=$B/run.log
R=pad/gen/recipes/one3_words.toml
DRAW="ps=2,tend=0.6,pclock=1,asteps=16,carry=0,cfg=2"
FH=${FH:-12}; EVERY=${EVERY:-120}; LR=${LR:-1.2e-4}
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
# the leg: run4 forks run3's end (step 218085) on the same recipe (train.pal_area 0.5) and data for 12 train-h: run3
# showed the caption still being learned while every held loss was flat (todo 222 part 1, rule 97). run3 forked
# run2's best.pt for 6 h with pal_area added, run2 forked run, run forked grown.pt. A reclaimed VM or the next session
# resumes LEG's own last.pt (--init only forks when OUT has none); INIT stays staged, as H0 is read from it
# run5 (owner 2026-12-19) forks run4's end with the front-only contrastive terms on the plan and the palette (the
# ladder put the caption's loss in the drawn palette: real plan +.035 follow, real palette on top +.29). Soft plan
# targets were dropped (owner 2026-12-19): their optimum is the data smeared by the kernel; the exact version is the
# PCA-tree head (arch.tree, the tree leg). The margins are one3_front_gap.py's on run4's session 1 end (todo 222 part 1); kg_session.py
# reads the gaps again at +30 train-min and stops the leg if neither has widened (PAD_GATE_AT, PAD_GATE_MIN)
case ${LEG:-run4} in
    run5) INIT=${INIT:-$W/run4/last.pt}
          X+=(--set train.contrast_front=1 --set train.contrast=1.0 --set train.contrast_m=1.5
              --set train.contrast_pal=1.0 --set train.contrast_pal_m=0.5) ;;
    # tree (owner 2026-12-19): run4's session 2 end (step 225067, 4879 train-min) with every plan head a hierarchical
    # softmax over a PCA tree of its centres (arch.tree), the heads distilled from run4's flat ones
    # (one3_tree_grow.py), on to run4's own end and decay, so it pairs with run4's session 3 on Kaggle: the held plan
    # CE is an exact likelihood under either head. One T4 trains and evals: the held CE every 10 train-min, one
    # draw eval at the end
    # (TP: a server-side copy of run4/last.pt at that point on HF, so a VM staged after run4 ends forks the same one)
    tree) TP=$W/tree_init.pt; INIT=${INIT:-$W/tree_grown.pt}; X+=(--set train.arch.tree=true)
          HN=84.00144251121415; DEC=0.03571367241222675; EVERY=1000000; END_EVAL=1
          [ -f $INIT ] || { [ "$($PY -c "import torch; print(torch.load('$TP', map_location='cpu',
              weights_only=False)['step'])")" = 225067 ] && $PY probes/palette/one3_tree_grow.py $TP $B/tgrown.pt \
              --recipe $R >> $L 2>&1 && cp $B/tgrown.pt $INIT; } || { ph "tree grow failed"; exit 1; } ;;
esac
INIT=${INIT:-$W/run3/last.pt}
# the first leg's init, grown once: the parent's end with the word tensors added
P=$O/lr_x04_taste/last.pt
[ "$INIT" != $W/grown.pt ] || [ -f $W/grown.pt ] || { $PY probes/palette/one3_grow.py $P $B/wgrown.pt \
    --old pad/gen/recipes/one3_pyr13.toml --recipe $R ${X[*]} >> $L 2>&1 && cp $B/wgrown.pt $W/grown.pt; } ||
    { ph "grow failed"; exit 1; }
# train time goes on from the init's (H0), so --hours is H0 + FH and the decay share is FH's last quarter
H0=$($PY -c "import torch; print(torch.load('$INIT', map_location='cpu', weights_only=False)['t'] / 3600)")
HN=${HN:-$($PY -c "print($H0 + $FH)")}; DEC=${DEC:-$($PY -c "print(0.25 * $FH / ($H0 + $FH))")}
ph "words fork: $FH train-h from ${H0} h at lr $LR, decay $DEC"
C=--compile
for k in 1 2; do
    $PY -m pad.gen.one3 $R ${X[*]} --out $OUT --init $INIT --no-fork-eval --hours $HN --fit $C \
        --set train.lr=$LR --set train.decay=$DEC --draw "$DRAW" --eval-every $EVERY >> $B/main.log 2>&1
    rc=$?; ph "main rc=$rc ($C)"
    [ $rc = 0 ] && break
    grep -qiE "triton|inductor|compile" $B/main.log && C="" || break  # a card torch.compile refuses: eager
done
[ -z "${END_EVAL:-}" ] || $PY -m pad.gen.one3 $R ${X[*]} --out $OUT/ev --eval-only $OUT/last.pt --draw "$DRAW" \
    --tag end >> $B/main.log 2>&1
mkdir -p $OUT/logs; cp $B/*.log $B/gpu.csv $OUT/logs/ 2>/dev/null
ph END
