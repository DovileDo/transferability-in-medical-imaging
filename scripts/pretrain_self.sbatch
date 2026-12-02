#!/bin/bash
#SBATCH --job-name=self50
#SBATCH --partition=purrlab_students
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=self50.%j.out

#   sbatch scripts/pretrain_self.sbatch
#   sbatch scripts/pretrain_self.sbatch breastmnist retinamnist
#
# Self-sources: a ResNet-50 trained from scratch on exactly the images the benchmark
# fine-tunes each target on (its frozen training split, 200-1100 images), with the
# single-dataset recipe of src/pretrain_loo.py and the target's fine-tuning validation split
# for checkpoint selection. They add no information beyond the fine-tuning data, so a
# transferability measure should not rank them first -- the self-source check. All eleven
# targets unless some are named; checkpoints go to models/self_resnet50/. A target whose .pt
# exists is skipped. The training sets are tiny, so the whole job is short.

TARGETS=("$@")
[ ${#TARGETS[@]} -gt 0 ] || TARGETS=(bloodmnist breastmnist dermamnist octmnist organamnist \
    organcmnist organsmnist pathmnist pneumoniamnist retinamnist tissuemnist)

echo "Running on $(hostname): ${TARGETS[*]}"
export TMPDIR=$HOME/tmp
ulimit -n "$(ulimit -Hn)"

module load Miniconda3/25.5.1-1
module load GCCcore/13.3.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/envs/similarity" || exit 1
export PYTHONNOUSERSITE=1

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO" || exit 1
OUT=models/self_resnet50
mkdir -p "$OUT"

RC=0
for t in "${TARGETS[@]}"; do
    if [ -f "$OUT/$t.pt" ]; then
        echo "=== $t: already finished, skipping"
        continue
    fi
    echo "=== $t: $(date '+%F %T')"
    python src/pretrain_loo.py --self "$t" --out "$OUT" \
        --workers "${SLURM_CPUS_PER_TASK:-8}" || { echo "=== $t FAILED"; RC=1; }
done
exit $RC
