#!/usr/bin/env bash
#SBATCH --job-name=math589-final
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=math589-final-%j.log
set -euo pipefail
# Submit from the repository root. Supply your allocation/partition at submission
# if your cluster requires them: sbatch --account=YOUR_ALLOCATION scripts/hpc_batch.sh
# Activate your prepared Python environment before sbatch; do not install in the job.
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/hpc
python3 -c 'import numpy, scipy; print(numpy.__version__, scipy.__version__)'
for repetition in 1 2 3; do
  for workers in 1 2 4; do
    python3 scripts/batch.py --workers "$workers" --count 180 --repeat "$repetition" \
      --output "results/hpc/workers-${workers}-repeat-${repetition}.json"
  done
done
python3 scripts/compare_batches.py results/hpc/workers-1-repeat-1.json results/hpc/workers-*-repeat-*.json
