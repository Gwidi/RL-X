#!/bin/bash
#SBATCH --job-name=v22_end_success_cont
#SBATCH --output=out_and_err_v22_end_success_cont_%j.txt
#SBATCH --error=out_and_err_v22_end_success_cont_%j.txt
#SBATCH --partition=proxima
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00


# Job 9770945 continued unchanged for 400,031,744 steps (about 4.5 h): same task, randomization and PPO, learning rate
# again 3e-5 -> 1e-5. Robot candidate; shows whether level landings at 4-5 m/s and to the right recover with more steps.
# The parent (ee3c6012...) is gitignored: copy modelsv22_end_success/latest.model to the cluster, or set PARENT_END.
# Submit from the repository root: sbatch experiments/v22_end_success_cont.sh --runner.track_wandb=False
# Every LANDING_V22_* setting is fixed here; variables left in the submitting shell are dropped.
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
for variable in $(compgen -v LANDING_V22_ || true); do unset "$variable"; done
export LANDING_V22_ARM=soft
export LANDING_V22_NR_ENVS=2048
export LANDING_V22_MINIBATCH=8192
export LANDING_V22_ENTROPY_COEF=0.001
export LANDING_V22_MIN_STD=0.05
export LANDING_V22_SLIP_SCALE=0
export LANDING_V22_REFERENCE=off
export LANDING_V22_SUCCESS_AT_END=1
export LANDING_V22_END_ROLL_DEG=15
export LANDING_V22_GAMMA=0.995
export LANDING_V22_MAX_SPEED=7
export LANDING_V22_SYMMETRIC_POSE=1
export LANDING_V22_FRONT_HIP=0.009
export LANDING_V22_RELEASE_TILT_DEG=30
export LANDING_V22_RELEASE_RATE_DPS=30
export LANDING_V22_RELEASE_RAMP_STEPS=0
export LANDING_V22_RANDOM_MASS_KG=2
export LANDING_V22_RANDOM_COM_M=0.03
export LANDING_V22_TORQUE_MIN_NM=14
export LANDING_V22_TORQUE_MAX_NM=18
export LANDING_V22_RANDOM_PD=0.1
export LANDING_V22_FRICTION_MIN=0.5
export LANDING_V22_FRICTION_MAX=1.25
export LANDING_V22_TOTAL_STEPS=400031744
export LANDING_V22_CONSTRAINTS_PER_ENV=320
export LANDING_V22_CONTACTS_PER_ENV=32
export LANDING_V22_CHECKPOINT="${PARENT_END:-$ROOT/modelsv22_end_success/latest.model}"
export LANDING_V22_PARENT_STEPS=200015872
grep -q SUCCESS_AT_END "$ROOT/experiments/train_landing_real_drives_mjx_v22.py" || {
    echo "Old code: the train script does not know LANDING_V22_SUCCESS_AT_END. Sync the repository first." >&2; exit 1; }
echo "ee3c6012f12048fd8167e68b43581bc1a064f69d70fb11e80ede2dc9b5f6f6b1  $LANDING_V22_CHECKPOINT" | sha256sum --check --quiet
export RUN_NAME=v22_end_success_cont_${SLURM_JOB_ID:-local}
echo "Parent: $LANDING_V22_CHECKPOINT  9770945 continued unchanged  steps: 400M"
exec bash "$ROOT/experiments/real_drives_mjx_v22.sh" "$@"
