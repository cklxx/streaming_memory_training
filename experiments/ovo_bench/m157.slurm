#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s,gpu-l40s-preempt,gpu-a100,gpu-a100-short,gpu-a100-preempt,gpu-h100
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r157/logs/%x_%j.out
# Same-budget Later-Use / Random / Recent / Later-Use+subject. Override with ARGS.
#   sbatch --export=ALL,ARGS='--part 0 --nparts 4' m157.slurm
#   sbatch --export=ALL,ARGS='--smoke 3' m157.slurm
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MEMC_MODEL=${MEMC_MODEL:-/data/gpfs/projects/punim2888/models/Qwen3.5-2B}
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
echo "START $(date +%s)"
eval "$PY m157.py ${ARGS:---part 0 --nparts 1}"
echo "END $(date +%s)"
