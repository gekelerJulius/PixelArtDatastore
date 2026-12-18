#!/bin/bash
# On a Colab VM, detached: stages code, data and the run folder from Hugging Face with no Drive and no token.
# /content/urls.txt holds "DEST URL" lines (signed, an hour long) made by the controller; DEST is under /content/dl.
set -uo pipefail
L=/content/stage.log; M=/content/mirror
t0=$(date +%s); ph(){ echo "[$(( $(date +%s)-t0 ))s] $*" >> $L; }
ph start
mkdir -p /content/PixelArtDatastore && tar -xzf /content/code.tgz -C /content/PixelArtDatastore && ph code unpacked
cd /content/PixelArtDatastore
(pip install -q "transformers==5.17.0" "scikit-learn==1.9.0" "lightgbm==4.7.0" "joblib==1.6.0" pytest \
   pgvector "psycopg[binary]" sqlalchemy alembic \
   imagehash einops timm open-clip-torch kornia scikit-image prdc zstandard faiss-cpu loky psutil numba \
   opencv-python-headless omegaconf >> /content/pip.log 2>&1; ph "pip done rc=$?") &
(apt-get -qq install -y zstd >/dev/null 2>&1; ph "zstd rc=$?") &
mkdir -p /content/dl && tar -xf /content/small.tar -C /content/dl
# 8 streams: one signed-URL stream ran ~37 MB/s
awk '{print $1; print $2}' /content/urls.txt | xargs -n2 -P8 sh -c \
  'mkdir -p "$(dirname /content/dl/$0)" && curl -sfL --retry 5 -o "/content/dl/$0" "$1" || echo "FAIL $0" >> /content/dl_fail.txt'
[ -s /content/dl_fail.txt ] && { ph "download FAILED $(wc -l < /content/dl_fail.txt)"; exit 1; }
ph "downloaded $(du -sh /content/dl | cut -f1)"
mkdir -p /content/v3
for f in /content/dl/data/v3/*; do
  case $f in *.part000) n=$(basename ${f%.part000}); cat /content/dl/data/v3/$n.part* > /content/v3/$n && rm /content/dl/data/v3/$n.part*;;
             *.part[0-9][0-9][0-9]) ;;
             *) [ -f $f ] && mv $f /content/v3/;; esac
done
# every v3 file against the sha256 taken on the Drive side
(cd /content && awk '{print $3"  "$1}' /content/dl/data/manifest.txt | sha256sum -c --quiet) \
  || { ph "v3 checksum FAILED"; exit 1; }
ph "v3 checked $(du -sh /content/v3 | cut -f1)"
wait
zstd -dq --rm -f /content/v3/crop_sig.npy.zst -o /content/v3/crop_sig.npy && ph "crop_sig unpacked"
mkdir -p scratchpad && ln -sfn /content/v3 scratchpad/v3
tar -xf /content/dl/data/hf.tar -C /content && tar -xf /content/dl/data/store.tar -C /content
cp /content/dl/data/pref_head.pkl scratchpad/
mkdir -p $M && mv /content/dl/runs $M/runs
ph "ckpt store hf placed"
HF_HUB_CACHE=/content/hf python -c "
from huggingface_hub import snapshot_download as s
for r in ['openai/clip-vit-base-patch32','google/siglip2-so400m-patch14-384','facebook/dinov2-small',
          'Qwen/Qwen3-0.6B']: s(r)  # the words path's encoder (pad.gen.words)
" >> /content/hf.log 2>&1; ph "hf public models rc=$?"
ph DONE
