#!/usr/bin/env bash
set -euo pipefail
cd /home/jn576/SVGVideo

mkdir -p \
  /home/jn576/SVGVideo/EchoMotion/outputs/motion_to_video/preprocess_motionfix_test_1013x3_preroll8_8 \
  /home/jn576/SVGVideo/EchoMotion/outputs/motion_to_video/motionfix_test_1013x3x2_echomotion_preroll8_8

prep_job=$(sbatch --parsable /home/jn576/SVGVideo/submit_motionfix_test_full_preprocess.sbatch)
echo "[submit] preprocess job: $prep_job"

gen_dep="afterok:$prep_job"
for i in 1 2 3 4; do
  jid=$(sbatch --parsable --dependency="$gen_dep" /home/jn576/SVGVideo/submit_motionfix_test_full_gen_2gpu_ada.sbatch)
  echo "[submit] ada 2gpu worker $i: $jid dependency=$gen_dep"
done
for i in 1 2; do
  jid=$(sbatch --parsable --dependency="$gen_dep" /home/jn576/SVGVideo/submit_motionfix_test_full_gen_1gpu_b200.sbatch)
  echo "[submit] b200 1gpu worker $i: $jid dependency=$gen_dep"
done
jid=$(sbatch --parsable --dependency="$gen_dep" /home/jn576/SVGVideo/submit_motionfix_test_full_gen_2gpu_a6000.sbatch)
echo "[submit] a6000 2gpu backup: $jid dependency=$gen_dep"
