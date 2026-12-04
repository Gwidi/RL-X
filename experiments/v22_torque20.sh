#!/bin/bash
#SBATCH --job-name=v22_torque20
#SBATCH --output=out_and_err_v22_torque20_%j.txt
#SBATCH --error=out_and_err_v22_torque20_%j.txt
#SBATCH --partition=proxima
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00



# Continues 9819955 (v22_symmetry_forward, 73.6% logged) for 100M steps with the drive torque limit raised from the randomized
# 14-18 Nm to a fixed 20 Nm (every joint, every episode). Question: how much of the failures (high speed, forward cone, right
# side at 6 m/s) is the torque limit. The robot logged 17-22 Nm in the first real drops, but the 16 Nm hardware limit is not
# confirmed to be higher: do not deploy this policy before the drive can really deliver 20 Nm.
# Everything else as v22_symmetry_forward (mass +-2 kg, COM +-3 cm, PD +-10%, friction 0.5-1.25, forward share 0.15, mirror loss
# 0.5, attitude 5, heights to 2 m, fast share 0.4), so the only change is the torque. Compare with 9819955 on the same grid
# (success_at_end, randomization off) at 16 and at 20 Nm.
# Submit from the repository root: sbatch experiments/v22_torque20.sh --runner.track_wandb=False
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
export LANDING_V22_TORQUE_MIN_NM=20
export LANDING_V22_TORQUE_MAX_NM=20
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
export LANDING_V22_TOTAL_STEPS=100139008
export LANDING_V22_CONSTRAINTS_PER_ENV=320
export LANDING_V22_CONTACTS_PER_ENV=32
# The parent as saved by job 9819955 on the cluster; else a copy in modelsv22_symmetry_forward/, or set PARENT_CONT.
PARENT="$ROOT/runs/soft_landing/landing_real_drives_mjx_soft_v22/v22_symmetry_forward_9819955/models/latest.model"
[[ -f "$PARENT" ]] || PARENT="$ROOT/modelsv22_symmetry_forward/latest.model"
export LANDING_V22_CHECKPOINT="${PARENT_CONT:-$PARENT}"
export LANDING_V22_PARENT_STEPS=400031744
grep -q LANDING_V22_ATTITUDE_PENALTY "$ROOT/experiments/train_landing_real_drives_mjx_v22.py" || {
    echo "Old code: the train script does not know LANDING_V22_FORWARD_SHARE. Sync the repository first." >&2; exit 1; }
echo "754571e3f2a5fbc6fbda6cb77cca175d4e792b5ea1e850acb8944b6f6bd0d986  $LANDING_V22_CHECKPOINT" | sha256sum --check --quiet
export RUN_NAME=v22_torque20_${SLURM_JOB_ID:-local}
echo "Parent: $LANDING_V22_CHECKPOINT  from 9819955, drive torque limit 20 Nm fixed  steps: 100M"
exec bash "$ROOT/experiments/real_drives_mjx_v22.sh" "$@"
