#!/bin/bash
#SBATCH --job-name=v22_height_speed
#SBATCH --output=out_and_err_v22_height_speed_%j.txt
#SBATCH --error=out_and_err_v22_height_speed_%j.txt
#SBATCH --partition=proxima
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00



# Heights and speeds from job 9777668, 400,031,744 steps. Release (base) height gets the levels 1.5, 1.75 and 2 m, one by
# one over the first 200M steps of this run (about 67M, 133M, 200M); all reached levels are sampled uniformly. 5-7 m/s is
# now 40% of the episodes (was 20%): vertical 10%, 0-2 21%, 2-3.5 18%, 3.5-5 11%. Everything else as 9777668: end-of-episode
# success with side roll <= 15 deg, gamma 0.995, randomization with friction, tilt and spin 30 deg(/s), PPO and learning
# rate 3e-5 -> 1e-5. The evaluation grid gets the three new heights, so its success rate is not comparable with 9777668.
# Submit from the repository root: sbatch experiments/v22_height_speed.sh --runner.track_wandb=False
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
export LANDING_V22_MAX_HEIGHT=2
export LANDING_V22_HEIGHT_RAMP_STEPS=200000000
export LANDING_V22_FAST_SHARE=0.4
export LANDING_V22_TOTAL_STEPS=400031744
export LANDING_V22_CONSTRAINTS_PER_ENV=320
export LANDING_V22_CONTACTS_PER_ENV=32
# The parent as saved by job 9777668 on the cluster; else a copy in modelsv22_end_success_cont/, or set PARENT_CONT.
PARENT="$ROOT/runs/soft_landing/landing_real_drives_mjx_soft_v22/v22_end_success_cont_9777668/models/latest.model"
[[ -f "$PARENT" ]] || PARENT="$ROOT/modelsv22_end_success_cont/latest.model"
export LANDING_V22_CHECKPOINT="${PARENT_CONT:-$PARENT}"
export LANDING_V22_PARENT_STEPS=400031744
grep -q LANDING_V22_MAX_HEIGHT "$ROOT/experiments/train_landing_real_drives_mjx_v22.py" || {
    echo "Old code: the train script does not know LANDING_V22_MAX_HEIGHT. Sync the repository first." >&2; exit 1; }
echo "1ad6acb1fd22fcb8bd81234f319143edb18bf7c78a5cab1027fce2c356efbee8  $LANDING_V22_CHECKPOINT" | sha256sum --check --quiet
export RUN_NAME=v22_height_speed_${SLURM_JOB_ID:-local}
echo "Parent: $LANDING_V22_CHECKPOINT  height up to 2 m (ramp 200M), 40% of episodes at 5-7 m/s, release tilt 30 deg  steps: 400M"
exec bash "$ROOT/experiments/real_drives_mjx_v22.sh" "$@"
