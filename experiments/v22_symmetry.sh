#!/bin/bash
#SBATCH --job-name=v22_symmetry
#SBATCH --output=out_and_err_v22_symmetry_%j.txt
#SBATCH --error=out_and_err_v22_symmetry_%j.txt
#SBATCH --partition=proxima
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00



# Continues 9779141 (heights up to 2 m, release tilt 10 deg) with a one-sided PPO mirror loss (releases moving right are trained towards the mirrored action of the policy on the mirrored, left-moving state)
# (the parent is much weaker moving right). Heights are full from the start (the parent already reached 2 m).
# Run together with v22_symmetry_attitude, which adds the attitude penalty and is otherwise identical. Same evaluation
# releases as the end of 9779141 (67.1%), so the logged success of the three is comparable.
# Submit from the repository root: sbatch experiments/v22_symmetry.sh --runner.track_wandb=False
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
export LANDING_V22_RELEASE_TILT_DEG=10
export LANDING_V22_RELEASE_RATE_DPS=30
export LANDING_V22_RELEASE_RAMP_STEPS=0
export LANDING_V22_RANDOM_MASS_KG=2
export LANDING_V22_RANDOM_COM_M=0.03
export LANDING_V22_TORQUE_MIN_NM=14
export LANDING_V22_TORQUE_MAX_NM=18
export LANDING_V22_RANDOM_PD=0.1
export LANDING_V22_FRICTION_MIN=0.5
export LANDING_V22_FRICTION_MAX=1.25
export LANDING_V22_MAX_HEIGHT=2
export LANDING_V22_HEIGHT_RAMP_STEPS=0
export LANDING_V22_SYMMETRY_COEF=0.5
export LANDING_V22_SYMMETRY_MODE=right_from_left
export LANDING_V22_FAST_SHARE=0.4
export LANDING_V22_TOTAL_STEPS=400031744
export LANDING_V22_CONSTRAINTS_PER_ENV=320
export LANDING_V22_CONTACTS_PER_ENV=32
# The parent as saved by job 9779141 on the cluster; else a copy in modelsv22_height_speed_tilt10/, or set PARENT_CONT.
PARENT="$ROOT/runs/soft_landing/landing_real_drives_mjx_soft_v22/v22_height_speed_tilt10_9779141/models/latest.model"
[[ -f "$PARENT" ]] || PARENT="$ROOT/modelsv22_height_speed_tilt10/latest.model"
export LANDING_V22_CHECKPOINT="${PARENT_CONT:-$PARENT}"
export LANDING_V22_PARENT_STEPS=400031744
grep -q LANDING_V22_SYMMETRY_COEF "$ROOT/experiments/train_landing_real_drives_mjx_v22.py" || {
    echo "Old code: the train script does not know LANDING_V22_SYMMETRY_COEF. Sync the repository first." >&2; exit 1; }
echo "bd7e3f52d274d0e2de58eb987d273b0b7c9b6da8e7dfe77ddfcf28a4e75caeb4  $LANDING_V22_CHECKPOINT" | sha256sum --check --quiet
export RUN_NAME=v22_symmetry_${SLURM_JOB_ID:-local}
echo "Parent: $LANDING_V22_CHECKPOINT  one-sided mirror loss (right from left) 0.5, height up to 2 m from the start, 40% at 5-7 m/s, release tilt 10 deg  steps: 400M"
exec bash "$ROOT/experiments/real_drives_mjx_v22.sh" "$@"
