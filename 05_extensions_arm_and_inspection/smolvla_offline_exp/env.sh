export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 XDG_CACHE_HOME=$PWD/cache HF_HOME=$HOME/.cache/huggingface TORCH_HOME=$PWD/cache/torch CUDA_CACHE_PATH=$PWD/cache/cuda
P=$HOME/nero_vla/environments/smolvla/bin/python
D=$HOME/nero_vla/data/lerobot/nero_color_sort_156_20261123
M=$(dirname "$P")/../lib/python3.12/site-packages/lerobot/policies/smolvla/modeling_smolvla.py
