#!/bin/bash

#SBATCH --job-name=save_labels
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

module load cuda/12.1.1 cudnn/12.1-v8.9.0 python3.9-anaconda
conda init bash
source ~/.bashrc
conda activate autodistill

cd /home/ashri/CityScapesProject
python save_labels.py