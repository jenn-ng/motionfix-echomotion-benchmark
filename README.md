# MotionVE benchmark generation

Editing human motion in video aims to change a person's movement according to a text instruction while preserving identity, scene content, and unaffected aspects of motion. Presently, evaluating such edits is a difficult task because source and target videos that differ only in the requested movement are challenging to capture. To address this gap, we present the **MotionVE** benchmark, a dataset that provides matched video pairs rendered from motion capture, giving researchers a reference performance for assessing whether an edit follows the instruction while simultaneously preserving the visual details of the source video.

We build MotionVE from human-annotated 3D motion pairs in the MotionFix test split. To keep the actor and scene consistent across the edit, we use EchoMotion to render the source and target motions as a single video, then split it into two clips. Automated filtering and independent review by two annotators yielded 150 triplets retained in our benchmark, each comprising a source video, a textual edit instruction, and a matched target video. This repository provides the code and saved recipe for reproducing the candidate videos prior to quality-screening procedures.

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

### Start rendering

With the dependencies activated and a GPU allocated, run this single command from the repo root to prepare and render the full saved recipe:

```bash
python replay_recipe.py && bash run_echomotion_generation_from_preprocess.sh
```

If you already have a prepared manifest under `work/prepared`, start rendering directly:

```bash
bash run_echomotion_generation_from_preprocess.sh
```

The Python script prepares the motion tensors and manifest. The shell script starts EchoMotion rendering and extracts the clips. For a smaller run, use the smoke example above or pass `--ids 000721` to the Python script. Set `GPUS="0 1"` on the shell command to use multiple visible GPUs. Use separate output directories for separate recipes or subsets. Rerun an interrupted generation with the same settings to reuse completed outputs and denoising checkpoints.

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

- **Actor and scene diversity.** Gemini receives source and target SMPL previews, numerical pose sequences, and the MotionFix edit instruction. Each prompt describes the actor and clothing, the environment and lighting, and a fixed camera framed to show the full body. The live workflow targets batch caps of 15% for fitness settings and for each clothing or setting family, and 20% for activewear. It retries prompts that exceed these quotas.
- **Motion representation.** We convert MotionFix axis-angle rotations to 6D rotations and extend the 22 body joints to 24 with two hand proxy joints. Each proxy extends the forearm past the wrist, and its trajectory is smoothed over time. We align the sequence using its initial orientation.
- **Framing.** We compute a joint bounding box over the concatenated sequence. For each axis, we divide its target span by its measured span and multiply by 0.90. We select the smallest candidate and clamp it to [0.30, 0.38]. The target spans are (0.70, 9.00, 0.55). Both motions share the same uniform scale, and centering uses the initial anchor along the first two axes.
- **Synthesis and trimming.** EchoMotion uses a 5B dual-modality diffusion transformer, a Wan 2.2 VAE, and a UMT5-XXL text encoder. Production renders use 832 × 1216 pixels at 24 fps and 75 inference steps, with three to four saved seeds per prompt. Each segment starts with at least eight copies of its initial pose, with additional copies as needed to satisfy T = 4n + 1. The manifest records the frame intervals used to remove the buffers and extract the clips.
