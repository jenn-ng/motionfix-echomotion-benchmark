# MotionFix -> EchoMotion Benchmark Pipeline

This document describes the MotionFix -> EchoMotion benchmark pipeline used in this repo. The goal is to generate photorealistic source/target video pairs from MotionFix source-target SMPL motion pairs while preserving actor identity and background appearance as much as possible.

The current benchmark recipe uses the MotionFix **test split only**.

With the current default plan:

```text
all MotionFix test motions x 3 Gemini prompts x 2 seeds
```

Each EchoMotion generation first produces one concatenated source-then-target video, then the runner trims preroll buffers and writes source, target, source-target, and side-by-side MP4s.

## High-Level Pipeline

1. **MotionFix test pair selection**

   Input: MotionFix dataset `.pth.tar` and `splits.json`.

   Output: selected MotionFix test IDs.

   Purpose: ensure benchmark examples come from the held-out MotionFix test split, not the training split.

2. **Gemini prompt generation**

   Input: one MotionFix source-target pair, its short MotionFix edit instruction, source/target SMPL preview media, and raw SMPL motion JSON.

   Output: detailed EchoMotion text prompt JSON, one prompt variant per iteration.

   Purpose: create diverse, detailed, photorealistic prompts without using previous EchoMotion outputs as context. The prompt describes one stable actor/setting/outfit for the full concatenated source-then-target generation.

3. **MotionFix SMPL -> EchoMotion tensor preprocessing**

   Input: MotionFix source and target SMPL arrays.

   Output: EchoMotion-compatible `.pt` motion tensor plus metadata in `manifest.jsonl`.

   Purpose: convert MotionFix's basic SMPL pose representation into the richer EchoMotion/DART-style tensor expected by EchoMotion. This includes fabricated missing joints/proxies, 6D rotations, global/canonicalized joint features, local motion features, translations, velocities, and bbox/framing scaling.

4. **Preroll and frame-count planning**

   Input: source frame count, target frame count, minimum source preroll, minimum target preroll.

   Output: concatenated raw motion sequence whose EchoMotion frame count satisfies `T % 4 == 1`.

   Purpose: duplicate disposable source frame 0 and target frame 0 at transition points, so startup flicker and source-target transition instability occur in frames that are trimmed away later.

5. **EchoMotion generation**

   Input: prepared EchoMotion motion tensor, detailed text prompt, seed, resolution, steps.

   Output: raw concatenated photorealistic source-then-target MP4 with preroll buffers still present.

   Purpose: generate a single video so the source and target portions share actor identity, clothing, background, and lighting.

6. **Video postprocessing**

   Input: raw concatenated MP4 and manifest frame metadata.

   Output: trimmed source MP4, trimmed target MP4, trimmed source-target MP4, and source-target side-by-side MP4.

   Purpose: remove preroll buffers and produce convenient benchmark artifacts.

## Key Design Choices

- **Concatenated generation**: source and target SMPLs are concatenated into one EchoMotion run. This improves source-target identity/background consistency compared with generating source and target separately.

- **Preroll buffers**: duplicate source frame 0 and target frame 0 before the visible source/target motions. Current default is minimum `8` duplicated source frames and `8` duplicated target frames. Extra duplicated preroll frames are added only as needed to satisfy EchoMotion's `T % 4 == 1` frame requirement.

- **Portrait resolution**: current benchmark default is `832 x 1216`. This was chosen because full-body human motion is easier to keep in frame than with landscape framing.

- **BBox/framing scaling**: current defaults are `target-span-x=0.70`, `target-span-y=9.00`, `target-span-z=0.55`, `bbox-margin=0.90`, `min-scale=0.30`, `max-scale=0.38`, `center-xy=true`.

- **Prompt diversity**: Gemini prompt generation enforces batch-level and per-motion diversity quotas. Defaults allow activewear but cap it, and require actor/setting diversity across prompt iterations for the same motion.

- **Shared distributed job queue**: multiple Slurm jobs can point to the same preprocess manifest and output directory. The generation runner uses lock directories, status markers, and denoise checkpoints to avoid duplicate work and resume after interruptions.

## Important Representation Notes

MotionFix and EchoMotion do not use the same SMPL conditioning format.

MotionFix pairs provide basic SMPL-like motion sequences:

```text
frame -> 69 floats
3 translation values + 22 axis-angle rotations x 3 values
```

Those 22 rotations include the root/global orientation plus 21 body joints. The data is enough to describe a moving SMPL body, but it does not include EchoMotion's full conditioning feature tensor.

EchoMotion expects a richer representation, currently prepared by `convert_motionfix_to_echomotion.py`:

```text
motion tensor shape: frames x 472
```

The conversion fabricates/derives what MotionFix does not provide directly:

- converts axis-angle rotations to 6D rotation features
- builds 24-joint SMPL-style body information expected by EchoMotion
- fabricates missing hand proxy joints
- computes joint positions and velocities
- computes translation and velocity features
- optionally canonicalizes the body direction into DART/EchoMotion-style coordinates
- optionally includes local/canonical motion features

This is not a true camera-conditioned renderer. Yaw/pitch/zoom-like changes are simulated by manipulating body/motion tensor coordinates and bbox scaling, not by passing explicit camera intrinsics/extrinsics to EchoMotion.

## Relevant Files To Commit

Commit these pipeline scripts/docs:

```text
MOTIONFIX_ECHOMOTION_BENCHMARK_README.md
prepare_motionfix_echomotion_preprocess.py
convert_motionfix_to_echomotion.py
scale_echomotion_motion_bbox.py
render_motionfix_pair_previews.py
run_echomotion_generation_from_preprocess.sh
run_motionfix_test_full_generation_worker.sh
submit_motionfix_test_full_preprocess.sbatch
submit_motionfix_test_full_gen_*.sbatch
submit_motionfix_test_full_pipeline.sh
```

Optional supporting scripts used during analysis/debugging:

```text
filter_echomotion_outputs_with_gemini.py
estimate_gemini_run_cost.py
analyze_startup_flicker.py
analyze_target_startup_instability.py
deflicker_startup_video.py
render_motionfix_mesh_comparisons_to_portrait_folders.py
```

Do **not** commit:

```text
.env
EchoMotion/outputs/
MotionFix/candidate_renders/
MotionFix/data/*.pth.tar
MotionFix/data/motionfix-dataset/motionfix.pth.tar
EchoMotion/ckpt/
local Python/Conda environments
large generated MP4/PT/NPY artifacts
```

## Installation Notes And Pitfalls

This repo depends on two research codebases with different environment assumptions. Installing them cleanly is the hardest part.

### MotionFix

MotionFix is used for its dataset, source-target SMPL pairs, edit instructions, and SMPL preview rendering.

Watch-outs:

- `MotionFix/data/motionfix-dataset/motionfix.pth.tar` is large and should not be committed.
- Loading the full MotionFix dataset can be slow and memory-heavy.
- Some dataset loading uses Python pickle/joblib/torch serialization. Use trusted local files only.
- Rendering full mesh SMPL previews may require `aitviewer`, OpenGL/EGL, compatible CUDA/PyTorch, and SMPL model files.
- Some MotionFix/aitviewer environments may fail on newer CUDA stacks with compatibility errors. If preview rendering fails, try rendering on a CPU-compatible node, a compatible GPU node, or pre-render previews elsewhere.
- Provide a MotionFix-compatible renderer Python with `--renderer-python` if the default path in the script does not match your environment.

### EchoMotion

EchoMotion is used for motion-to-video generation.

Watch-outs:

- EchoMotion generation must run from an environment with EchoMotion's dependencies installed. Set `PYTHON_BIN` if the default path in the script does not match your environment.
- `convert_motionfix_to_echomotion.py` imports EchoMotion dependencies such as `smplx`; running it from the wrong environment can fail with `ModuleNotFoundError: No module named 'smplx'`.
- EchoMotion checkpoints under `EchoMotion/ckpt/` are large and should not be committed.
- Generation requires CUDA GPUs. Running from a login shell without `nvidia-smi`/CUDA will fail.
- EchoMotion frame count must satisfy `T % 4 == 1`. The preprocess script handles this by adding disposable preroll frames.
- Longer videos are slower and may be lower quality. The concatenated source-target method is slower than separate 81-frame generations.

### Gemini

Gemini is used only for prompt generation and optional later filtering.

Watch-outs:

- Store `GEMINI_API_KEY` in `.env` or the process environment.
- `.env` must never be committed.
- The preprocessing script logs prompt JSON and Gemini payloads under the preprocess output directory.
- Prompt generation is resumable through `manifest.jsonl`; already completed prompt iterations are skipped.

## Preprocessing Script

Main script:

```text
prepare_motionfix_echomotion_preprocess.py
```

Purpose: select MotionFix pairs, render/find SMPL previews, call Gemini for detailed prompts, convert source-target SMPLs to EchoMotion tensors, apply bbox/framing, and write a manifest.

### Important Arguments

Dataset and selection:

```text
--dataset PATH                 MotionFix .pth.tar dataset
--split-file PATH              MotionFix splits.json
--split train|val|test|all     Select split; use test for benchmark
--ids ID ...                   Explicit IDs
--num-pairs N                  Number of pairs to process
--random                       Random sample when IDs omitted
--fill-random                  Fill missing IDs randomly
--selection-seed N             Reproducible selection seed
```

Prompt generation:

```text
--iterations-per-pair N
--iteration-counts ID:N ...
--gemini-model MODEL
--gemini-retries N
--gemini-temperature FLOAT
--raw-smpl-max-frames N        Optional downsample of raw SMPL JSON sent to Gemini
--avoid-prompts-from PATH ...  Prior prompts to avoid, if explicitly desired
```

Diversity controls:

```text
--enforce-diversity-quotas
--max-fitness-setting-pct FLOAT
--max-activewear-pct FLOAT
--max-same-setting-family-pct FLOAT
--max-same-clothing-family-pct FLOAT
--quota-retries N
--enforce-iteration-diversity
--max-pair-fitness-appearances N
--min-pair-activewear-appearances N
--max-pair-activewear-pct FLOAT
--iteration-repeat-retry-threshold N
--distinct-iteration-settings / --allow-repeat-iteration-settings
--distinct-iteration-actors / --allow-repeat-iteration-actors
--distinct-iteration-clothing
```

Preview controls:

```text
--preview-dir PATH
--generated-preview-dir PATH
--render-missing-previews / --no-render-missing-previews
--require-previews / --allow-missing-previews
--renderer-python PATH
```

Motion/tensor/framing controls:

```text
--prepare-motion / --skip-motion-prep
--width 832
--height 1216
--steps 75
--source-start-dup 8
--target-start-dup 8
--target-span-x 0.70
--target-span-y 9.00
--target-span-z 0.55
--bbox-margin 0.90
--min-scale 0.30
--max-scale 0.38
--center-xy / --no-center-xy
--force
--preprocess-manifest PATH
--keep-evidence
--dry-run
```

### Default Full Test-Set Preprocess Command

```bash
python /path/to/SVGVideo/prepare_motionfix_echomotion_preprocess.py \
  --split test \
  --num-pairs <NUM_TEST_PAIRS> \
  --iterations-per-pair 3 \
  --selection-seed <SELECTION_SEED> \
  --output-dir /path/to/output/preprocess_motionfix_test_<N>x3_preroll8_8 \
  --gemini-model gemini-3.5-flash-lite \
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
```

## EchoMotion Generation Runner

Main script:

```text
run_echomotion_generation_from_preprocess.sh
```

Purpose: read one or more preprocess `manifest.jsonl` files, build a generation queue, run EchoMotion, and postprocess each output into source/target/source-target/side-by-side MP4s.

### Important Environment Variables

```text
ROOT                         repo root
PYTHON_BIN                   Python executable with EchoMotion dependencies
BATCH_DIRS                   one or more preprocess output dirs containing manifest.jsonl
OUT_DIR                      generation output directory
EXPECTED_PROMPTS             expected prompt rows; protects against partial preprocess outputs
ALLOW_PARTIAL                set 1 to allow fewer prompts than EXPECTED_PROMPTS
SEEDS_PER_PROMPT             number of seeds per prompt
SEED_BASE                    deterministic seed base
SEEDS                        optional explicit seed list
GPUS                         space-separated GPU IDs, e.g. "0 1"
CUDA_VISIBLE_DEVICES         used if GPUS is unset
CLAIM_ALL                    set 1 for shared distributed queue mode
STAGGER_SECONDS              delay between GPU workers
CRF                          final MP4 encode quality, default 18
DENOISE_CKPT_INTERVAL        save denoise checkpoint interval
LEASE_STALE_SECONDS          stale lock threshold, default 10800
HEARTBEAT_SECONDS            lock heartbeat interval, default 1800
```

### Default Manual Generation Command

```bash
cd /path/to/SVGVideo
BATCH_DIRS="/path/to/preprocess_output" \
OUT_DIR="/path/to/generation_output" \
EXPECTED_PROMPTS=<NUM_TEST_PAIRS_TIMES_3> \
SEEDS_PER_PROMPT=2 \
SEED_BASE=<SEED_BASE> \
CLAIM_ALL=1 \
STAGGER_SECONDS=90 \
CRF=18 \
DENOISE_CKPT_INTERVAL=1 \
LEASE_STALE_SECONDS=10800 \
HEARTBEAT_SECONDS=1800 \
bash /path/to/SVGVideo/run_echomotion_generation_from_preprocess.sh
```

If the runner is launched inside a Slurm allocation, it auto-detects GPUs through `nvidia-smi` unless `GPUS` or `CUDA_VISIBLE_DEVICES` is set.

## Slurm Benchmark Launch

For Slurm-based systems, use the provided sbatch files as templates. The recommended structure is one preprocessing job followed by one or more dependent generation worker jobs that all share the same manifest and output directory.

The generation jobs depend on successful preprocessing:

```text
sbatch --dependency=afterok:<preprocess_job_id> generation_worker.sbatch
```

All generation jobs share:

```text
EchoMotion/outputs/motion_to_video/<generation_output>/jobs.jsonl
EchoMotion/outputs/motion_to_video/<generation_output>/locks/
EchoMotion/outputs/motion_to_video/<generation_output>/status/
```

This lets multiple generation jobs run concurrently without duplicating outputs, regardless of the exact GPU type or count requested by each sbatch template.


## Post-Generation Filtering (Work In Progress)

Filtering is not yet finalized, but the current WIP approach is included so future users can reproduce and improve it.

Main script:

```text
filter_echomotion_outputs_with_gemini.py
```

Purpose: evaluate generated EchoMotion source-target examples with Gemini/VLM review and organize each generation into a provisional quality bucket.

Current recommended mode is **categorical**, not numeric. Each video is rated in six categories:

```text
anatomical_plausibility_body_integrity
motion_realism
global_temporal_instability
hand_local_instability
body_proportion_unrealism
framing_body_visibility_failure
```

Each category receives one of:

```text
acceptable
borderline
auto_reject
```

The script currently ignores whether the original text edit instruction was followed. It focuses only on whether the generated photorealistic video is visually usable for a benchmark. This is intentional: edit-following can be evaluated separately from video quality.

### Current Categorical Bucket Logic

Default categorical behavior:

```text
if any category is auto_reject -> autoreject
else if >= 3 categories are borderline -> manual_review
else if confidence is below threshold -> manual_review
else -> pass
```

The organized output buckets are:

```text
pass/no-autoreject-at-most-2-borderline/
pass/no-autoreject-at-least-3-borderline/
autoreject/
```

Each bucket contains one folder per seed/generation. That seed folder contains hardlinked copies of the existing MP4 artifacts: raw pre-buffer-removal video, post-buffer source-target concat, source-only, target-only, and side-by-side MP4s. It also contains a compact per-seed metadata JSON plus a full archival metadata JSON.

### Filtering Inputs And Outputs

Input:

```text
generation output folder containing *_side-by-side.mp4 plus matching *_source.mp4 and *_target.mp4
```

Output:

```text
evaluation_manifest.jsonl
selected_videos.txt
autoreject/<seed_job_id>/*.mp4
pass/no-autoreject-at-most-2-borderline/<seed_job_id>/*.mp4
pass/no-autoreject-at-least-3-borderline/<seed_job_id>/*.mp4
pass/no-autoreject-at-most-2-borderline/borderline_count_samples/
all_seed_metadata.jsonl         compact metadata, one JSON object per line
all_seed_metadata_full.jsonl    archival metadata, one JSON object per line
organization_summary.json
evidence/                      optional temporary clips/frame sheets; deleted by default after organization
```

The `evaluation_manifest.jsonl` stores the raw Gemini response, selected bucket, model, token usage metadata when available, thresholds, and evidence mode. The post-organization `*_metadata.json` files are compact per-seed records intended for day-to-day inspection and downstream indexing. The matching `*_metadata_full.json` files preserve the verbose archival per-seed record, including the raw filter row, fuller motion metadata, and fuller prompt-generation metadata. The combined metadata is written only as JSONL for scalability: `all_seed_metadata.jsonl` is compact, and `all_seed_metadata_full.jsonl` is archival.

### Important Filtering Arguments

```text
--input-dir PATH
--output-dir PATH
--rating-mode numeric|categorical
--selection first-per-motion|all
--limit N
--model MODEL
--temperature FLOAT
--retries N
--include-side-by-side / --no-include-side-by-side
--include-end-clips
--include-end-sheets
--end-seconds FLOAT
--force
--preprocess-manifest PATH
--keep-evidence
--dry-run
```

Categorical thresholds:

```text
--categorical-autoreject-count-ge N
--categorical-borderline-autoreject-ge N
--categorical-borderline-manual-review-ge N
--categorical-low-confidence-autoreject
--manual-confidence-below FLOAT
```

Numeric calibration thresholds, older mode:

```text
--accept-all-scores-le N
--accept-average-score-le FLOAT
--accept-max-score-le N
--reject-any-score-ge N
```

### Example Filtering Command

```bash
python /path/to/SVGVideo/filter_echomotion_outputs_with_gemini.py \
  --input-dir /path/to/generation_output \
  --output-dir /path/to/filter_output \
  --rating-mode categorical \
  --selection all \
  --limit <NUM_VIDEOS_TO_EVALUATE> \
  --model gemini-3.6-flash \
  --temperature 0 \
  --retries 3 \
  --categorical-autoreject-count-ge 1 \
  --categorical-borderline-manual-review-ge 3 \
  --include-side-by-side
```

For a smaller calibration pass, use `--selection first-per-motion` and a modest `--limit`. For full-batch filtering, use `--selection all` and set the limit to the number of side-by-side videos to evaluate.

### Filtering Caveats

- This stage is WIP and should be calibrated against human labels before being treated as final benchmark inclusion logic.
- Gemini/VLM judgments can vary across model versions and repeated calls.
- The current best-performing tested approach was categorical review with stricter language around severe failures.
- `gemini-3.6-flash` performed better than lighter models in the small calibration tests, but it is more expensive.
- Videos with several borderline categories should usually be manually reviewed even if they are not automatic rejects.
- Hand artifacts are separated from global flicker because hand/finger instability is a known weak spot in this pipeline.
- The script is resumable: existing rows in `evaluation_manifest.jsonl` are reused unless `--force
--preprocess-manifest PATH
--keep-evidence` is passed.

## Resume, Locks, And Failure Behavior

Preprocessing resume:

- `prepare_motionfix_echomotion_preprocess.py` appends rows to `manifest.jsonl`.
- Existing completed `(pair_id, iteration)` rows are skipped on rerun.
- Prompt JSON and motion tensor paths are preserved.

Generation resume:

- Completed jobs write `status/<job_id>.done`.
- Failed jobs write `status/<job_id>.failed`.
- Each job has a denoise checkpoint: `<job_id>_denoise_ckpt.pt`.
- Rerunning the worker skips completed outputs and resumes/retries incomplete jobs.

Lease locks:

- Each claimed job creates `locks/<job_id>.lock/`.
- The lock includes `owner.env` with host, PID, Slurm job ID, GPU, and index.
- A heartbeat timestamp is written every `HEARTBEAT_SECONDS`, default 30 minutes.
- A lock is considered stale after `LEASE_STALE_SECONDS`, default 3 hours.
- Stale locks are reclaimed if the owning process/job is gone or the heartbeat is too old.

Slurm requeue:

- Generation sbatches include `#SBATCH --requeue`.
- The worker guards against too many Slurm restarts with `MAX_SLURM_RESTARTS`, default `3`.
- Requeue support depends on cluster policy; do not assume every preemption is automatically recovered unless Slurm is configured for it.

## Monitoring Commands

Check Slurm jobs:

```bash
squeue -u "$USER"
```

Watch generation logs:

```bash
tail -f /path/to/generation_output/slurm-*.out
```

Count completed/failed jobs:

```bash
find /path/to/generation_output/status -name '*.done' | wc -l
find /path/to/generation_output/status -name '*.failed' | wc -l
```

Count side-by-side MP4s:

```bash
find /path/to/generation_output -name '*side-by-side.mp4' | wc -l
```

Inspect stale locks:

```bash
find /path/to/generation_output/locks -maxdepth 2 -name owner.env -print
```

## Common Problems

### `No CUDA GPUs are available`

You are not inside a GPU allocation, CUDA is not visible, or `CUDA_VISIBLE_DEVICES`/`GPUS` points to a nonexistent GPU. Run `nvidia-smi` first.

### `nvidia-smi: command not found`

You are likely on a login/non-GPU shell or a node without NVIDIA tooling loaded. Submit or enter a GPU job.

### `ModuleNotFoundError: No module named 'smplx'`

The converter is being run from the wrong Python environment. Use an environment with EchoMotion dependencies installed, and set `PYTHON_BIN` accordingly.

### SMPL preview rendering fails

The MotionFix rendering environment may not be compatible with the current GPU/CUDA stack. Try another node, CPU rendering if supported, or pre-render previews elsewhere. The preprocess script can reuse existing previews from `--preview-dir`.

### Jobs are pending forever with dependency issues

Check whether the preprocess job failed. Generation jobs use `afterok:<preprocess_job_id>`, so they will never run if preprocessing exits nonzero.

### Duplicate or skipped jobs

The intended behavior is that workers skip jobs already done or currently claimed. If progress stalls, inspect `locks/` and `status/`. Lease locks should reclaim dead claims after the stale threshold.

### Output quality is poor

Likely causes include difficult motion, EchoMotion training prior mismatch, motion tensor conversion artifacts, hands/proxy ambiguity, prompt mismatch, long sequence length, or bad seed. Post-generation filtering is required for benchmark curation.
