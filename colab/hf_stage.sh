#!/bin/bash
# On a Colab VM, detached: stages code, data and the run folder from Hugging Face with no Drive and no token.
# /content/urls.txt holds "DEST URL SHA256" lines (signed, an hour long) made by the controller; DEST is under
# /content/dl. Each file is checked against HF's sha256 by its download worker as it lands, still in the page cache,
# eight at a time beside the other downloads: the one pass over 54 GB after the download took 13 of 23 minutes.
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
mkdir -p /content/dl && { [ ! -f /content/small.tar ] || tar -xf /content/small.tar -C /content/dl; }  # Kaggle hands it unpacked
# 8 streams: one signed-URL stream ran ~37 MB/s
: > /content/dl_fail.txt
awk '{print $1, $2, ($3 == "" ? "-" : $3)}' /content/urls.txt | xargs -n3 -P8 sh /content/PixelArtDatastore/colab/hf_fetch.sh
[ -s /content/dl_fail.txt ] && { ph "download or sha256 FAILED $(wc -l < /content/dl_fail.txt)"; exit 1; }
ph "downloaded $(du -sh /content/dl | cut -f1)"
mkdir -p /content/v3
for f in /content/dl/data/v3/*; do
  # part by part, each gone once appended: the disk holds the data once plus a part, not the largest file twice
  case $f in *.part000) n=$(basename ${f%.part000}); : > /content/v3/$n
                        for p in /content/dl/data/v3/$n.part*; do cat $p >> /content/v3/$n && rm $p; done;;
             *.part[0-9][0-9][0-9]) ;;
             *) [ -f $f ] && mv $f /content/v3/;; esac
done
# every v3 file at its size on the Drive side: its bytes are HF's, checked part by part above, and a joined file is
# its parts in order, so a missing or short part is all that is left to catch
(cd /content && awk '{print $1, $2}' /content/dl/data/manifest.txt | while read -r f n; do
   [ "$(stat -c %s "$f" 2>/dev/null)" = "$n" ] || echo "$f"; done > /content/size_bad.txt)
[ -s /content/size_bad.txt ] && { ph "v3 size check FAILED: $(head -3 /content/size_bad.txt | tr '\n' ' ')"; exit 1; }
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
