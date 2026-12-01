#!/bin/bash
#SBATCH -A info5100.202610 -p gpu-short --gres=gpu:h200:1 -t 01:00:00 -c 16 --mem=64G
#SBATCH -o /scratch/%u/info7375-p3/logs/%x-%j.out
# trainer.py on the NEU Explorer cluster, with Qwen2.5-7B-Instruct from the Hugging Face cache there:
#   sbatch -J wsp part3/trainer.sbatch --steps 1        (from /scratch/$USER/info7375-p3)
set -u
export HF_HOME=/scratch/$USER/hf-home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd /scratch/$USER/info7375-p3/part3
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/scratch/$USER/envs/agentflow/bin/python trainer.py --out /scratch/$USER/info7375-p3/runs/$SLURM_JOB_NAME "$@"
