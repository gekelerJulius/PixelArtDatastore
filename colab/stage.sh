#!/bin/bash
# Copied to /content and run detached by the controlling session: colab upload, then nohup bash.
# Runs on the Colab VM, detached. Stages code, data, models; logs each phase with its wall time.
set -uo pipefail
D=/content/drive/MyDrive/PixelArtDatastore
L=/content/stage.log
t0=$(date +%s); ph(){ echo "[$(( $(date +%s)-t0 ))s] $*" >> $L; }
ph start
mkdir -p /content/PixelArtDatastore && tar -xzf /content/code.tgz -C /content/PixelArtDatastore && ph code unpacked
cd /content/PixelArtDatastore
# the pins, then the rest of pyproject that pad imports (colab/imports.py checks it)
(pip install -q "transformers==5.17.0" "scikit-learn==1.9.0" "lightgbm==4.7.0" "joblib==1.6.0" pytest \
   pgvector "psycopg[binary]" sqlalchemy alembic \
   imagehash einops timm open-clip-torch kornia scikit-image prdc zstandard faiss-cpu loky psutil numba \
   opencv-python-headless omegaconf >> /content/pip.log 2>&1; ph "pip done rc=$?") &
(apt-get -qq install -y zstd >/dev/null 2>&1; ph "zstd rc=$?") &
mkdir -p /content/v3 /content/store /content/hf
# big files first, 4 at a time: one drivefs stream is latency-bound
ls -S $D/v3 | xargs -P4 -I{} sh -c "cp -n '$D/v3/{}' /content/v3/ && echo \"\$(date +%s) {}\" >> /content/copy.log"
ph "v3 copied $(du -sh /content/v3 | cut -f1)"
wait
zstd -dq --rm -f /content/v3/crop_sig.npy.zst -o /content/v3/crop_sig.npy && ph "crop_sig unpacked"
mkdir -p scratchpad && ln -sfn /content/v3 scratchpad/v3  # scratchpad/ is untracked, so not in the tarball
cp -n $D/runs/one3_pyr8/last.pt /content/pyr8_last.pt
cp -n $D/scratchpad/pref_head.pkl scratchpad/
cp -rn $D/store/. /content/store/
cp -rn $D/hf/. /content/hf/
ph "ckpt store hf copied"
# the gated DINOv3 comes from the Drive cache; fetch the public judges now so training can run offline
HF_HUB_CACHE=/content/hf python -c "
from huggingface_hub import snapshot_download as s
for r in ['openai/clip-vit-base-patch32','google/siglip2-so400m-patch14-384','facebook/dinov2-small']: s(r)
" >> /content/hf.log 2>&1; ph "hf public models rc=$?"
ph DONE
