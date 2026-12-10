#!/bin/bash
#SBATCH --job-name=dabit_eval_save
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/b5dh/DaBiT/logs/dabit_eval_save_%j.out
cd /projects/b5dh/DaBiT
.venv/bin/python test_dabit.py -i ./blur_tests \
  -o /projects/b5dh/dabit_eval_ft_lpips \
  --model /projects/b5dh/dabit_ft_best_lpips_snapshot.pth \
  --save_videos
