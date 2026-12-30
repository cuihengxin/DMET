#!/bin/bash
#SBATCH --partition=GPUPublic
#SBATCH -N 1
#SBATCH -J pywork
#SBATCH --cpus-per-task=28
#SBATCH --gres=gpu:4
#SBATCH --mem=240G
#SBATCH -o test.log
#SBATCH -e test.err

set -e
start_ts=$(date +%s)
echo "start time: $(date +'%Y-%m-%d %H:%M:%S')" >> test.log

finish() {
    status=$?
    end_ts=$(date +%s)
    elapsed=$((end_ts - start_ts))
    days=$((elapsed / 86400))
    hh=$((elapsed / 3600 % 24))
    mm=$((elapsed / 60 % 60))
    ss=$((elapsed % 60))
    {
        echo "end time: $(date +'%Y-%m-%d %H:%M:%S')"
        printf "elapsed: %dd %02d:%02d:%02d\n" "$days" "$hh" "$mm" "$ss"
        echo "exit code: $status"
    } >> test.log
    exit "$status"
}
trap finish EXIT

source activate gpu-dmet-py311
GPU_DIR=/gpfs/share/home/2501110357/03gpu_aimp
export PYTHONPATH="$GPU_DIR/AIMP-main:$GPU_DIR:${PYTHONPATH:-}"
export OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hostname
python -u "$GPU_DIR/01input/main-aimp-ae.py" -i ./
