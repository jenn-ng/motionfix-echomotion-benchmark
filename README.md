# MotionVE benchmark generation

Generate matched source and target RGB clips with a MotionFix edit instruction. The pipeline converts MotionFix SMPL-H motion into EchoMotion conditioning, renders a single concatenated sequence, discards startup and transition buffers, and extracts both clips. The repository covers candidate creation through video postprocessing. The automated quality screen and human selection follow this stage.

## Setup

Use Linux, Git, FFmpeg with libx264, and an NVIDIA CUDA GPU for EchoMotion. Install Xvfb for the live prompt workflow if you need to render motion previews on a headless server.

```bash
bash setup_upstream.sh
```

This fetches the MotionFix and EchoMotion revisions used by the project and applies the included EchoMotion patch. The patch contains the generation settings, attention changes, and denoising resume support used for the benchmark. The upstream projects and their assets are subject to their respective terms.

1. Download the processed MotionFix dataset using the [MotionFix instructions](https://github.com/atnikos/motionfix#getting-motionfix-dataset). Place `motionfix.pth.tar` in `MotionFix/data/motionfix-dataset/`, or pass `--dataset /path/to/motionfix.pth.tar`. For new prompts, use the supplied test split JSON or pass it with `--split-file`.
2. Obtain the SMPL-H models from the authorized source listed by [MotionFix](https://github.com/atnikos/motionfix). Place `SMPLH_NEUTRAL.npz` under `MotionFix/data/body_models/smplh/`. To use a different parent directory, pass `--body-model-dir /path/to/body_models`. MotionFix preview rendering may also need the upstream body assets.
3. Create and activate the CUDA environment following [EchoMotion's installation instructions](https://github.com/D2I-ai/EchoMotion), including their package fixes and checkpoint download. Place checkpoints inside `EchoMotion/ckpt/`. In that environment, also install `joblib` and `scipy` for preprocessing. Run the commands below from this repo root with the environment active.

## Replay the original generation recipe

The recipe records the source MotionFix IDs, original edit instructions, scene prompts, seeds, render dimensions, inference step counts, and clip boundaries for the **5,129 candidates** sent to screening. It spans **515 motion pairs** and **1,543 prompt variants**. Replay uses the recorded prompts and requires no Gemini account. Differences in GPU kernels and software environments can affect output pixels.

```bash
# Prepare one prompt variant and its recorded seeds.
python replay_recipe.py --limit 1 --output-dir work/smoke/prepared

# Inspect the job plan without a GPU.
BUILD_ONLY=1 BATCH_DIRS=work/smoke/prepared OUT_DIR=work/smoke/generated \
  bash run_echomotion_generation_from_preprocess.sh

# Render the planned jobs on GPU 0.
GPUS=0 BATCH_DIRS=work/smoke/prepared OUT_DIR=work/smoke/generated \
  bash run_echomotion_generation_from_preprocess.sh
```

For all candidates, run `python replay_recipe.py --output-dir work/prepared`, then run the shell script with its default directories. Set `GPUS="0 1"` to use multiple visible GPUs. `--ids 000721` replays just that motion. Use separate output directories for separate recipes or subsets. Rerun an interrupted generation with the same settings to reuse completed outputs and denoising checkpoints.

`jobs.jsonl` records the motion ID, instruction, scene prompt, seed, and relative output directory for every candidate. Each output directory contains clips ending in `_source.mp4` and `_target.mp4`, along with concatenated and side-by-side previews. The recipe describes candidates before review. The final curated 150 triplets and review decisions are separate deliverables.

## Generate new candidates

Install the [MotionFix preview environment](https://github.com/atnikos/motionfix) separately and pass its interpreter with `--renderer-python`. Alternatively, pass `--preview-dir` with pre-rendered source and target SMPL clips named `<id>_source_…_smpl_mesh.mp4` and `<id>_target_…_smpl_mesh.mp4`. Set `GEMINI_API_KEY` in your environment for this workflow.

```bash
python prepare_motionfix_echomotion_preprocess.py \
  --split test --num-pairs 1 --iterations-per-pair 3 \
  --renderer-python /path/to/motionfix-env/bin/python \
  --enforce-diversity-quotas --enforce-iteration-diversity \
  --output-dir work/new/prepared
GPUS=0 BATCH_DIRS=work/new/prepared OUT_DIR=work/new/generated \
  bash run_echomotion_generation_from_preprocess.sh
```

The prompt model defaults to Gemini 3.5 Flash-Lite and can be overridden with `--gemini-model`. Set `--num-pairs` and optionally `--ids` to choose a larger set. This workflow samples new scene prompts and defaults to three seeds per prompt. Use the replay workflow to reproduce the original candidate selection and its exact seed lists.

## Reference settings

- Prompt variants request a stable actor, outfit, setting, and camera across both motions. The live workflow retries prompt generations that exceed diversity quotas.
- Each motion begins with at least eight repeated initial poses. The planner adds any extra copies needed to make the concatenated frame count satisfy `T % 4 == 1`. The manifest records the exact retained frame intervals.
- One scale applies across both sequences. Take the minimum over the three ratios of target span to joint bounding-box span, multiplied by 0.90, then clamp to [0.30, 0.38]. Target spans are (0.70, 9.00, 0.55). Centering uses the initial anchor along the first two axes.
- The production recipe uses portrait 832 × 1216 output at 24 fps and 75 inference steps.
