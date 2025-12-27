#!/bin/bash
#SBATCH -A irel                  # change if your project account is different
#SBATCH -p u22
#SBATCH -c 16                        # number of CPU cores
#SBATCH -G 1                 # request 1 GPU (increase if you add multi-GPU support)
#SBATCH --mem-per-cpu=2G
#SBATCH -w gnode085
#SBATCH --time=4-00:00:00            # 4 days (max for medium QoS)
#SBATCH -o /home2/yajat.lakhanpal/train_out_%j.txt
#SBATCH -e /home2/yajat.lakhanpal/train_err_%j.txt

echo "Job started at $(date) on $(hostname)"

# Go to your code directory
cd /home2/yajat.lakhanpal

# Activate your virtual environment
source pls/bin/activate

cd pretrain
# Make sure checkpoint directory exists
mkdir -p /home2/yajat.lakhanpal/pretrain/checkpoints

# Run your training script
python3 multilingual_qwen3_training.py --resume-from latest --max-steps 500000 
# Deactivate venv
deactivate

echo "Job finished at $(date)"
