#!/bin/bash
#SBATCH --job-name=v22_symmetry_scratch512
#SBATCH --output=out_and_err_v22_symmetry_scratch512_%j.txt
#SBATCH --error=out_and_err_v22_symmetry_scratch512_%j.txt
#SBATCH --partition=proxima
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=36:00:00


# From scratch, hidden width 512 (v22_symmetry_scratch256 / v22_symmetry_scratch512 differ only in it). Recipe of v22_scratch_wide
# (1024 envs, minibatch 64, std floor 0.05, success at the end, gamma 0.995, randomization) plus the targets of the continuations from
# 9779141: base height ramped to 2 m over the first 150M steps, 40% of episodes at 5-7 m/s, release tilt 10 deg, one-sided mirror
# loss (right from left, 0.5). Question: does a wider network keep the forward flights that the mirror loss cost in 9816025/9816026?
# 700,055,552 steps. No parent file is needed. Submit from the repository root:
#   sbatch experiments/v22_symmetry_scratch512.sh --runner.track_wandb=False
# Every LANDING_V22_* setting is fixed here; variables left in the submitting shell are dropped.
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
for variable in $(compgen -v LANDING_V22_ || true); do unset "$variable"; done
export LANDING_V22_ARM=soft
export LANDING_V22_FRESH=1
export LANDING_V22_NR_ENVS=1024
export LANDING_V22_TOTAL_STEPS=700055552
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
export LANDING_V22_RELEASE_RAMP_STEPS=40000000
export LANDING_V22_RANDOM_MASS_KG=2
export LANDING_V22_RANDOM_COM_M=0.03
export LANDING_V22_TORQUE_MIN_NM=14
export LANDING_V22_TORQUE_MAX_NM=18
export LANDING_V22_RANDOM_PD=0.1
export LANDING_V22_FRICTION_MIN=0.5
export LANDING_V22_FRICTION_MAX=1.25
export LANDING_V22_MAX_HEIGHT=2
export LANDING_V22_HEIGHT_RAMP_STEPS=150000000
export LANDING_V22_FAST_SHARE=0.4
export LANDING_V22_SYMMETRY_COEF=0.5
export LANDING_V22_SYMMETRY_MODE=right_from_left
export LANDING_V22_HIDDEN_UNITS=512
export LANDING_V22_CONSTRAINTS_PER_ENV=320
export LANDING_V22_CONTACTS_PER_ENV=32
grep -q HIDDEN_UNITS "$ROOT/experiments/train_landing_real_drives_mjx_v22.py" || {
    echo "Old code: the train script does not know LANDING_V22_HIDDEN_UNITS. Sync the repository first." >&2; exit 1; }
export RUN_NAME=v22_symmetry_scratch512_${SLURM_JOB_ID:-local}
echo "From scratch  front hip 0.009 (front feet 27.5 cm apart, as all recent models)  success at end (side roll <= 15 deg), no braking reward, gamma 0.995  randomized incl. friction 0.5-1.25  width 512, mirror loss 0.5, heights to 2 m (ramp 150M), 40% fast  steps: 700M"
exec bash "$ROOT/experiments/real_drives_mjx_v22.sh" "$@"
