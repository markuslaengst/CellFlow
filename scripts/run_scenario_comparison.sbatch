#!/bin/bash
#SBATCH --job-name=rfm_scenarios
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log
#SBATCH --nice=10000
#
# Runs scripts/run_scenario_comparison.py in the rfm_cellflow container on a GPU node.
#
#   sbatch CellFlow/scripts/run_scenario_comparison.sbatch CellFlow/scripts/configs/eb_scenarios_3d_fixed_gaussian.yaml
#   sbatch CellFlow/scripts/run_scenario_comparison.sbatch <config.yaml> --overwrite --set training.num_iterations=5000
#
# The first argument is the configuration; all further arguments go to the script. The log is written
# to rfm_scenarios_<jobid>.log in the submission directory.
set -euo pipefail

WS=/lustre/groups/ml01/workspace/markus.laengst
IMG=$WS/images/rfm_cellflow.sqsh
REPO=$WS/CellFlow

if [ $# -lt 1 ]; then echo "usage: sbatch $0 <config.yaml> [script arguments]"; exit 1; fi

# The container mounts the workspace only under /lustre; the login node also calls it /ictstr01.
in_container() {
    local path=$1
    [[ $path = /* ]] || path=$SLURM_SUBMIT_DIR/$path
    echo "${path/#\/ictstr01\//\/lustre\/}"
}
CONFIG=$(in_container "$1")
shift
ARGS=()
while [ $# -gt 0 ]; do                        # --output takes a path: translate it like the configuration
    if [ "$1" = "--output" ] && [ $# -ge 2 ]; then ARGS+=("$1" "$(in_container "$2")"); shift 2
    else ARGS+=("$1"); shift; fi
done

echo "config: $CONFIG"
echo "args:   ${ARGS[*]:-}"
srun --mpi=none \
     --container-image="$IMG" \
     --container-mounts="$WS:$WS,$HOME:$HOME" \
     --container-workdir="$REPO" \
     bash -c 'nvidia-smi --query-gpu=name --format=csv,noheader; exec python scripts/run_scenario_comparison.py "$@"' \
     _ "$CONFIG" "${ARGS[@]}"
