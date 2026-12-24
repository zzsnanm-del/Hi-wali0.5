#!/usr/bin/env bash
set -euo pipefail
export HOME=/task/home PYTHONPATH=/task/src/HOV-SG HOVSG_MPL_BACKEND=Agg MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4
export HF_HOME=/task/cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=/task/cache/torch
scene="${1:-hssd-house-105515301-173104305}"
[[ "$scene" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
output="${2:-/task/maps}"
settings="${3:-}"
args=()
if [[ -n "$settings" ]]; then
 while IFS= read -r value; do args+=("$value"); done < <(/task/envs/hovsg/bin/python /task/scripts/build_overrides.py "$settings")
else
 args+=(pipeline.skip_frames=10)
fi
cd /task/src/HOV-SG
/task/envs/hovsg/bin/python -u application/create_graph.py \
 main.package_path=/task/src/HOV-SG/hovsg main.dataset=hm3dsem main.dataset_path=/task/data \
 main.scene_id="$scene" main.split=val main.save_path="$output" \
 models.clip.checkpoint=/task/checkpoints/laion2b_s32b_b79k.bin \
 models.sam.checkpoint=/task/checkpoints/sam_vit_h_4b8939.pth \
 "${args[@]}" +pipeline.camera_height=auto +pipeline.single_floor=true hydra.run.dir=/task/runs/"$scene"
