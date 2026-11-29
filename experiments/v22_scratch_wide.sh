#!/bin/bash
#SBATCH --job-name=v22_scratch_wide
#SBATCH --output=out_and_err_v22_scratch_wide_%j.txt
#SBATCH --error=out_and_err_v22_scratch_wide_%j.txt
#SBATCH --partition=proxima
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00


# From scratch with the task of job 9770945: no braking reward, success judged once 5 s after release (side roll <= 15 deg),
# gamma 0.995, domain randomization with floor friction, speeds to 7 m/s, tilt and spin 30 deg(/s). No hip-motion penalty,
# no posture reward. Release pose symmetric with right front hip 0.009 rad (front feet 27.5 cm apart, as all recent models); v22_scratch_narrow
# differs only in that. PPO as the from-scratch job 9761553 (1024 envs, minibatch 64, std 0.15, std floor 0.05; tilt and
# spin ramped over the first 40M steps), 500,039,680 steps, about 11 h. No parent file is needed.
# Not tried before: learning from scratch with success only at the end and with randomization from the first step.
# Submit from the repository root: sbatch experiments/v22_scratch_wide.sh --runner.track_wandb=False
# Every LANDING_V22_* setting is fixed here; variables left in the submitting shell are dropped.
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
for variable in $(compgen -v LANDING_V22_ || true); do unset "$variable"; done
export LANDING_V22_ARM=soft
export LANDING_V22_FRESH=1
export LANDING_V22_NR_ENVS=1024
export LANDING_V22_TOTAL_STEPS=500039680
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
export LANDING_V22_RELEASE_RAMP_STEPS=40000000
export LANDING_V22_RANDOM_MASS_KG=2
export LANDING_V22_RANDOM_COM_M=0.03
export LANDING_V22_TORQUE_MIN_NM=14
export LANDING_V22_TORQUE_MAX_NM=18
export LANDING_V22_RANDOM_PD=0.1
export LANDING_V22_FRICTION_MIN=0.5
export LANDING_V22_FRICTION_MAX=1.25
export LANDING_V22_CONSTRAINTS_PER_ENV=320
export LANDING_V22_CONTACTS_PER_ENV=32
grep -q SUCCESS_AT_END "$ROOT/experiments/train_landing_real_drives_mjx_v22.py" || {
    echo "Old code: the train script does not know LANDING_V22_SUCCESS_AT_END. Sync the repository first." >&2; exit 1; }
export RUN_NAME=v22_scratch_wide_${SLURM_JOB_ID:-local}
echo "From scratch  front hip 0.009 (front feet 27.5 cm apart, as all recent models)  success at end (side roll <= 15 deg), no braking reward, gamma 0.995  randomized incl. friction 0.5-1.25  steps: 500M"
exec bash "$ROOT/experiments/real_drives_mjx_v22.sh" "$@"
