#!/bin/bash

#SBATCH --job-name=training
#SBATCH --mail-user=ashri@umich.edu ##MODIFY THIS LINE!
#SBATCH --mail-type=END,FAILED
#SBATCH --nodes=1
#SBATCH --account=engin1
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --mem-per-gpu=48GB
#SBATCH --cpus-per-gpu=4
#SBATCH --time=00-03:00:00
#SBATCH --output=/home/%u/CityScapesProject/job_logs/%x-%j.log

set -e

# conda init bash
# source ~/.bashrc
# conda activate autodistill

cd /home/ashri/CityScapesProject

python train.py