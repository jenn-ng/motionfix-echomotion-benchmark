#!/usr/bin/env bash
set -euo pipefail

cd /home/jn576/SVGVideo

export BATCH_DIRS="${BATCH_DIRS:-/home/jn576/SVGVideo/EchoMotion/outputs/motion_to_video/preprocess_motionfix_test_1013x3_preroll8_8}"
export OUT_DIR="${OUT_DIR:-/home/jn576/SVGVideo/EchoMotion/outputs/motion_to_video/motionfix_test_1013x3x2_echomotion_preroll8_8}"
export EXPECTED_PROMPTS="${EXPECTED_PROMPTS:-3039}"
export SEEDS_PER_PROMPT="${SEEDS_PER_PROMPT:-2}"
export SEED_BASE="${SEED_BASE:-20260806}"
export ALLOW_PARTIAL="${ALLOW_PARTIAL:-0}"

# Multiple sbatch jobs/nodes safely share the same OUT_DIR.
export CLAIM_ALL="${CLAIM_ALL:-1}"
export STAGGER_SECONDS="${STAGGER_SECONDS:-90}"
export LEASE_STALE_SECONDS="${LEASE_STALE_SECONDS:-10800}"
export HEARTBEAT_SECONDS="${HEARTBEAT_SECONDS:-1800}"

export DEFAULT_WIDTH="${DEFAULT_WIDTH:-832}"
export DEFAULT_HEIGHT="${DEFAULT_HEIGHT:-1216}"
export DEFAULT_STEPS="${DEFAULT_STEPS:-75}"
export CRF="${CRF:-18}"
export DENOISE_CKPT_INTERVAL="${DENOISE_CKPT_INTERVAL:-1}"
export MAX_SLURM_RESTARTS="${MAX_SLURM_RESTARTS:-3}"

mkdir -p "$OUT_DIR"

restart_count="${SLURM_RESTART_COUNT:-0}"
if [[ "$restart_count" =~ ^[0-9]+$ ]] && (( restart_count > MAX_SLURM_RESTARTS )); then
  echo "[guard] SLURM_RESTART_COUNT=$restart_count exceeds MAX_SLURM_RESTARTS=$MAX_SLURM_RESTARTS; refusing more automatic restarts."
  exit 3
fi

if [[ ! -s "$BATCH_DIRS/manifest.jsonl" ]]; then
  echo "[guard] preprocess manifest missing: $BATCH_DIRS/manifest.jsonl"
  exit 2
fi

printf '[worker] job_id=%s restart_count=%s host=%s out=%s batch=%s\n' "${SLURM_JOB_ID:-manual}" "$restart_count" "$(hostname)" "$OUT_DIR" "$BATCH_DIRS"
bash /home/jn576/SVGVideo/run_echomotion_generation_from_preprocess.sh
