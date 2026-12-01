#!/bin/bash
#SBATCH --job-name=rfm_notebook
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
#SBATCH --nice=10000
#
# Executes a notebook in place (outputs written into the file) in the rfm_cellflow container on a GPU node,
# with the notebook's directory as the working directory.
#
#   sbatch CellFlow/scripts/execute_notebook.sbatch data/mesc_cell_cycle_scenarios.ipynb
#   sbatch --dependency=afterok:<jobid> CellFlow/scripts/execute_notebook.sbatch \
#       CellFlow/docs/notebooks/riemannian_mesc_cell_cycle_3d_fixed_gaussian.ipynb
#
# A failing cell fails the job and leaves the file unchanged. The log is rfm_notebook_<jobid>.log in the
# submission directory.
set -euo pipefail

WS=/lustre/groups/ml01/workspace/markus.laengst
IMG=$WS/images/rfm_cellflow.sqsh

if [ $# -ne 1 ]; then echo "usage: sbatch $0 <notebook.ipynb>"; exit 1; fi

# The container mounts the workspace only under /lustre; the login node also calls it /ictstr01.
NB=$1
[[ $NB = /* ]] || NB=$SLURM_SUBMIT_DIR/$NB
NB=${NB/#\/ictstr01\//\/lustre\/}

echo "notebook: $NB"
srun --mpi=none \
     --container-image="$IMG" \
     --container-mounts="$WS:$WS,$HOME:$HOME" \
     --container-workdir="$(dirname "$NB")" \
     bash -c 'nvidia-smi --query-gpu=name --format=csv,noheader
              exec jupyter nbconvert --to notebook --execute --inplace \
                  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "$1"' \
     _ "$NB"
