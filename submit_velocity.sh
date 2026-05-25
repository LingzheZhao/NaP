#!/usr/bin/env bash

# Optional: load ETH proxy
# module load eth_proxy

# create job script with compute demands
### MODIFY HERE FOR YOUR JOB ###

cat <<EOT > job.sh
#!/bin/bash

#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_4090:1
#SBATCH --time=120:00:00
#SBATCH --mem-per-cpu=8G
#SBATCH --mail-type=END
#SBATCH --job-name="validate-velocity-$(date +"%Y-%m-%dT%H:%M")"
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Run inside container
bash train_singularity_velocity.sh
EOT

sbatch job.sh
rm job.sh