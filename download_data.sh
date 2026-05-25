#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "=== Downloading other assets from Google Drive ==="
mkdir -p sample_data
mkdir -p output/HumanoidIm/pulse_vae_iclr
mkdir -p UniPhys/data/babel_state-action-text-pairs
mkdir -p UniPhys/output/UniPhys/checkpoints
mkdir -p UniPhys/output/HumanoidIm/pulse_vae_iclr

gdown https://drive.google.com/uc?id=1bLp4SNIZROMB7Sxgt0Mh4-4BLOPGV9_U -O sample_data/ # amass_isaac_gender_betas_unique
gdown https://drive.google.com/uc?id=1Vi-zrSIga9Da9alhiMDes-yf2pxkvObP -O sample_data/ # amass_isaac_standing_upright_slim_long
gdown https://drive.google.com/uc?id=1BDUJ3nlub9tv1fF0UMANVUryJo1h5-lo -O sample_data/ # amass_isaac_simple_run_upright_slim
gdown https://drive.google.com/uc?id=1ztyljPCzeRwQEJqtlME90gZwMXLhGTOQ -O output/HumanoidIm/pulse_vae_iclr/ # Humanoid.pth
gdown https://drive.google.com/uc?id=1ztyljPCzeRwQEJqtlME90gZwMXLhGTOQ -O UniPhys/output/HumanoidIm/pulse_vae_iclr/ # Humanoid.pth
gdown https://drive.google.com/uc?id=1g8Cf-V0wrFpFuZT2SO8wMauR19QN6MOi -O UniPhys/output/UniPhys/checkpoints/uniphys_T32.ckpt # UniPhys pretrained checkpoint
gdown https://drive.google.com/uc?id=1lIAXvQo8ALDd-alLJvSJgQzpuxKqueZC -O UniPhys/output/UniPhys/train_data_stats.npy # training data stats [mean,std]
gdown https://drive.google.com/uc?id=1JdQFAbA_UkijiMLu5Q69KDePtbYZyO14 -O UniPhys/data/babel_state-action-text-pairs/text_embedding_dict_clip.pkl

echo "=== Downloading checkpoints from Hugging Face ==="
bash download_checkpoints.sh

echo "=== Done ==="
