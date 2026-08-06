#!/bin/bash
#SBATCH --job-name=echo-test-2a6000
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --time=168:00:00
#SBATCH --output=/home/jn576/SVGVideo/EchoMotion/outputs/motion_to_video/motionfix_test_1013x3x2_echomotion_preroll8_8/slurm-2a6000-%j.out
#SBATCH --error=/home/jn576/SVGVideo/EchoMotion/outputs/motion_to_video/motionfix_test_1013x3x2_echomotion_preroll8_8/slurm-2a6000-%j.err
#SBATCH --requeue

set -euo pipefail
bash /home/jn576/SVGVideo/run_motionfix_test_full_generation_worker.sh
