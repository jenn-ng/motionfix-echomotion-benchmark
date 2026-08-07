#!/bin/bash
#SBATCH --job-name=mfix-test-prep-1013x3
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --time=72:00:00
#SBATCH --output=/home/jn576/SVGVideo/EchoMotion/outputs/motion_to_video/preprocess_motionfix_test_1013x3_preroll8_8/slurm-preprocess-%j.out
#SBATCH --error=/home/jn576/SVGVideo/EchoMotion/outputs/motion_to_video/preprocess_motionfix_test_1013x3_preroll8_8/slurm-preprocess-%j.err

set -euo pipefail
cd /home/jn576/SVGVideo

OUT="/home/jn576/SVGVideo/EchoMotion/outputs/motion_to_video/preprocess_motionfix_test_1013x3_preroll8_8"
mkdir -p "$OUT"

python /home/jn576/SVGVideo/prepare_motionfix_echomotion_preprocess.py \
  --split test \
  --num-pairs 1013 \
  --iterations-per-pair 3 \
  --selection-seed 20260806 \
  --output-dir "$OUT" \
  --gemini-model gemini-3.1-flash-lite \
  --gemini-service-tier flex \
  --gemini-timeout 900 \
  --gemini-retries 8 \
  --gemini-temperature 0.7 \
  --enforce-diversity-quotas \
  --enforce-iteration-diversity \
  --max-fitness-setting-pct 15 \
  --max-activewear-pct 20 \
  --max-same-setting-family-pct 15 \
  --max-same-clothing-family-pct 15 \
  --max-pair-fitness-appearances 1 \
  --max-pair-activewear-pct 20 \
  --iteration-repeat-retry-threshold 4 \
  --quota-retries 3 \
  --width 832 \
  --height 1216 \
  --steps 75 \
  --source-start-dup 8 \
  --target-start-dup 8 \
  --target-span-x 0.70 \
  --target-span-y 9.00 \
  --target-span-z 0.55 \
  --bbox-margin 0.90 \
  --min-scale 0.30 \
  --max-scale 0.38 \
  --center-xy
