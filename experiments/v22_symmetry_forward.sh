#!/bin/bash
#SBATCH --job-name=v22_symmetry_forward
#SBATCH --output=out_and_err_v22_symmetry_forward_%j.txt
#SBATCH --error=out_and_err_v22_symmetry_forward_%j.txt
#SBATCH --partition=proxima
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00



# Continues 9816026 (v22_symmetry_attitude: mirror loss right from left 0.5 + attitude penalty 5), which gained the right side but lost the
# narrow forward cone (0.5-1.25 m, 4-7 m/s, forward +-10 deg: 76% -> 55%). Training releases directions uniformly in azimuth, so
# the +-10 deg cone is about 5% of episodes. One change: forward_share 0.15 sends an extra 15% of episodes into a window of +-20 deg
# around forward, symmetric so left and right stay balanced for the mirror loss (about 24% of episodes within +-20 deg instead of 11%).
# Everything else as v22_symmetry_attitude, 400M more steps. Success is comparable with 9816026 only roughly: the direction mix differs.
# Submit from the repository root: sbatch experiments/v22_symmetry_forward.sh --runner.track_wandb=False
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
export LANDING_V22_ATTITUDE_PENALTY=5
export LANDING_V22_FAST_SHARE=0.4
export LANDING_V22_FORWARD_SHARE=0.15
export LANDING_V22_FORWARD_HALF_DEG=20
export LANDING_V22_TOTAL_STEPS=400031744
export LANDING_V22_CONSTRAINTS_PER_ENV=320
export LANDING_V22_CONTACTS_PER_ENV=32
# The parent as saved by job 9816026 on the cluster; else a copy in modelsv22_symmetry_attitude/, or set PARENT_CONT.
PARENT="$ROOT/runs/soft_landing/landing_real_drives_mjx_soft_v22/v22_symmetry_attitude_9816026/models/latest.model"
[[ -f "$PARENT" ]] || PARENT="$ROOT/modelsv22_symmetry_attitude/latest.model"
export LANDING_V22_CHECKPOINT="${PARENT_CONT:-$PARENT}"
export LANDING_V22_PARENT_STEPS=400031744
grep -q LANDING_V22_ATTITUDE_PENALTY "$ROOT/experiments/train_landing_real_drives_mjx_v22.py" || {
    echo "Old code: the train script does not know LANDING_V22_FORWARD_SHARE. Sync the repository first." >&2; exit 1; }
echo "bcbc2716972d1a529e21f167977072e5a6213ce29c1d45cefe08d0b530bbf843  $LANDING_V22_CHECKPOINT" | sha256sum --check --quiet
export RUN_NAME=v22_symmetry_forward_${SLURM_JOB_ID:-local}
echo "Parent: $LANDING_V22_CHECKPOINT  from 9816026, + extra 15% of episodes within +-20 deg of forward  steps: 400M"
exec bash "$ROOT/experiments/real_drives_mjx_v22.sh" "$@"
