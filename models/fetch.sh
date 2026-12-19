#!/usr/bin/env bash
# The backbones that ship as their own repo rather than through transformers,
# pinned to the commit models/backbones.py was written against. Weights come
# from the Hugging Face hub on first load.
set -e
cd "$(dirname "$0")"
get() { [ -d "$1" ] || git clone -q https://github.com/$2 "$1"; git -C "$1" checkout -q "$3"; }
get eupe facebookresearch/EUPE f6cdf04
get lingbot Robbyant/lingbot-vision 151e463
