#!/usr/bin/env bash
set -euo pipefail

# Second half of MotionFix -> EchoMotion pipeline.
# Reads preprocess manifests/prompts/tensors, runs EchoMotion motion_to_video,
# then splits each concatenated source-target MP4 into source, target, and side-by-side MP4s.
# Safe to rerun: completed final outputs are skipped; interrupted denoising resumes from per-job checkpoints.

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ECHOMOTION="$(realpath "${ECHOMOTION_DIR:-$ROOT/EchoMotion}")"
PYTHON_BIN="$(command -v "${PYTHON_BIN:-python}")"
PYTHON_BIN="$(realpath -s "$PYTHON_BIN")"
GENERATE_PY="$ECHOMOTION/generate.py"

resolve_ffmpeg() {
  if [[ -n "${FFMPEG_BIN:-}" && -x "${FFMPEG_BIN}" ]]; then
    printf '%s
' "$FFMPEG_BIN"
    return 0
  fi
  if command -v ffmpeg >/dev/null 2>&1; then
    command -v ffmpeg
    return 0
  fi
  local imageio_candidate
  imageio_candidate="$($PYTHON_BIN - <<'PYFFMPEG' 2>/dev/null || true
try:
    import imageio_ffmpeg
    print(imageio_ffmpeg.get_ffmpeg_exe())
except Exception:
    pass
PYFFMPEG
)"
  if [[ -n "$imageio_candidate" && -x "$imageio_candidate" ]]; then
    printf '%s
' "$imageio_candidate"
    return 0
  fi
  for candidate in "${CONDA_PREFIX:-}/bin/ffmpeg" "/usr/bin/ffmpeg" "/usr/local/bin/ffmpeg"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      printf '%s
' "$candidate"
      return 0
    fi
  done
  return 1
}

FFMPEG_BIN="$(resolve_ffmpeg || true)"
if [[ "${BUILD_ONLY:-0}" != "1" && -z "$FFMPEG_BIN" ]]; then
  echo "ffmpeg not found. Install ffmpeg, load the ffmpeg module, or set FFMPEG_BIN=/path/to/ffmpeg." >&2
  exit 127
fi

if [[ -n "${BATCH_DIRS:-}" ]]; then
  read -r -a BATCH_DIRS_DEFAULT <<< "$BATCH_DIRS"
else
  BATCH_DIRS_DEFAULT=("$ROOT/work/prepared")
fi

OUT_DIR="${OUT_DIR:-$ROOT/work/generated}"
OUT_DIR="$(realpath -m "$OUT_DIR")"
LOG_DIR="$OUT_DIR/logs"
JOBS_JSONL="$OUT_DIR/jobs.jsonl"
STATUS_DIR="$OUT_DIR/status"
LOCK_DIR="$OUT_DIR/locks"
LEASE_STALE_SECONDS="${LEASE_STALE_SECONDS:-10800}"
HEARTBEAT_SECONDS="${HEARTBEAT_SECONDS:-1800}"

SEEDS="${SEEDS:-}"
SEED_BASE="${SEED_BASE:-20260724}"
SEEDS_PER_PROMPT="${SEEDS_PER_PROMPT:-3}"

DEFAULT_WIDTH="${DEFAULT_WIDTH:-832}"
DEFAULT_HEIGHT="${DEFAULT_HEIGHT:-1216}"
DEFAULT_FRAMES="${DEFAULT_FRAMES:-241}"
DEFAULT_STEPS="${DEFAULT_STEPS:-75}"
CRF="${CRF:-18}"
DENOISE_CKPT_INTERVAL="${DENOISE_CKPT_INTERVAL:-1}"
STAGGER_SECONDS="${STAGGER_SECONDS:-90}"
export EXPECTED_PROMPTS="${EXPECTED_PROMPTS:-0}"
ALLOW_PARTIAL="${ALLOW_PARTIAL:-0}"

if [[ "${BUILD_ONLY:-0}" == "1" ]]; then
  GPU_ARRAY=(planning)
elif [[ -n "${GPUS:-}" ]]; then
  read -r -a GPU_ARRAY <<< "$GPUS"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
else
  mapfile -t GPU_ARRAY < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)
fi
if [[ "${#GPU_ARRAY[@]}" -lt 1 ]]; then
  echo "No GPUs found. Set GPUS=\"0 1 2 3\"." >&2
  exit 1
fi

mkdir -p "$OUT_DIR" "$LOG_DIR" "$STATUS_DIR" "$LOCK_DIR"

build_jobs() {
  "$PYTHON_BIN" - "$JOBS_JSONL" "$SEED_BASE" "$SEEDS_PER_PROMPT" "$SEEDS" "${BATCH_DIRS_DEFAULT[@]}" <<'BUILDJOBSPY'
import hashlib
import json
import random
import re
import sys
from pathlib import Path

jobs_path = Path(sys.argv[1])
seed_base = int(sys.argv[2])
seeds_per_prompt = int(sys.argv[3])
explicit_seeds = [int(x) for x in sys.argv[4].split()] if sys.argv[4].strip() else None
batch_dirs = [Path(x) for x in sys.argv[5:]]

def slug(text, limit=80):
    out = re.sub(r'[^a-z0-9]+', '-', str(text).lower()).strip('-')
    return (out[:limit].strip('-') or 'motion')

def prompt_prefix(prompt):
    return prompt[:60].replace(' ', '_').replace(',', '_')

def stable_seed(job_key, slot):
    digest = hashlib.sha256(f'{seed_base}:{job_key}:{slot}'.encode()).digest()
    value = int.from_bytes(digest[:4], 'big')
    return 1000 + (value % 900000000)

prompt_rows = []
seen_prompt_keys = set()
for batch_dir in batch_dirs:
    manifest = batch_dir / 'manifest.jsonl'
    if not manifest.exists():
        print(f'[build_jobs] missing manifest, skipping: {manifest}', file=sys.stderr)
        continue
    for line in manifest.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        result = row.get('prompt_result') or {}
        motion_info = row.get('motion_info') or {}
        prompt = result.get('prompt')
        motion = motion_info.get('final_prepared_tensor') or motion_info.get('bbox_tensor')
        if not prompt or not motion:
            continue
        if not Path(motion).is_file():
            raise SystemExit(f'Prepared tensor missing: {motion}')
        seed_overrides = row.get('generation_seeds') or row.get('seeds')
        if seed_overrides is not None:
            if isinstance(seed_overrides, int):
                seed_overrides = [seed_overrides]
            else:
                seed_overrides = [int(x) for x in seed_overrides]
        pair_id = str(row['pair_id'])
        iteration = int(row.get('iteration') or 1)
        batch_name = batch_dir.name
        key = (batch_name, pair_id, iteration)
        if key in seen_prompt_keys:
            continue
        seen_prompt_keys.add(key)
        edit = str(row.get('edit_instruction') or 'motion')
        frames = int(motion_info.get('frames') or 241)
        split_frame = int(motion_info.get('split_frame') or ((frames + 1) // 2))
        source_visible_start = motion_info.get('source_visible_start_frame')
        source_visible_end = motion_info.get('source_visible_end_frame')
        target_visible_start = motion_info.get('target_visible_start_frame')
        target_visible_end = motion_info.get('target_visible_end_frame')
        source_start_dup = motion_info.get('source_start_dup')
        target_start_dup = motion_info.get('target_start_dup')
        source_start_buffer = motion_info.get('source_start_buffer')
        target_start_buffer = motion_info.get('target_start_buffer')
        width = int(motion_info.get('width') or 832)
        height = int(motion_info.get('height') or 1216)
        steps = int(motion_info.get('steps') or 75)
        order_index = len(prompt_rows)
        prompt_rows.append({
            'order_index': order_index,
            'batch': batch_name,
            'pair_id': pair_id,
            'prompt_iteration': iteration,
            'edit_instruction': edit,
            'edit_slug': slug(edit, 54),
            'prompt': prompt,
            'prompt_json_path': row.get('prompt_json_path'),
            'input_motion': str(Path(motion).resolve()),
            'motion_basename': Path(motion).stem,
            'frames': frames,
            'split_frame': split_frame,
            'source_visible_start_frame': source_visible_start,
            'source_visible_end_frame': source_visible_end,
            'target_visible_start_frame': target_visible_start,
            'target_visible_end_frame': target_visible_end,
            'source_start_dup': source_start_dup,
            'target_start_dup': target_start_dup,
            'source_start_buffer': source_start_buffer,
            'target_start_buffer': target_start_buffer,
            'width': width,
            'height': height,
            'steps': steps,
            'seed_overrides': seed_overrides,
        })

if not prompt_rows:
    raise SystemExit('No complete prompt+motion rows found in preprocess manifests.')

pair_order = []
for row in prompt_rows:
    if row['pair_id'] not in pair_order:
        pair_order.append(row['pair_id'])
rows_by_pair_iter = {(row['pair_id'], row['prompt_iteration']): row for row in prompt_rows}
all_iterations = sorted({row['prompt_iteration'] for row in prompt_rows})

seed_cache = {}
def row_seeds(row):
    key = (row['batch'], row['pair_id'], row['prompt_iteration'])
    if key not in seed_cache:
        if row.get('seed_overrides'):
            seed_cache[key] = row['seed_overrides']
        elif explicit_seeds:
            seed_cache[key] = explicit_seeds
        else:
            base_key = f"{row['batch']}:{row['pair_id']}:v{row['prompt_iteration']:02d}:{row['edit_slug']}"
            seed_cache[key] = [stable_seed(base_key, slot) for slot in range(1, seeds_per_prompt + 1)]
    return seed_cache[key]

jobs = []
prompt_index_by_key = {
    (row['pair_id'], row['prompt_iteration']): idx
    for idx, row in enumerate(prompt_rows, start=1)
}
max_seed_slots = max(len(row_seeds(row)) for row in prompt_rows)
for seed_slot in range(1, max_seed_slots + 1):
    for iteration in all_iterations:
        for pair_id in pair_order:
            row = rows_by_pair_iter.get((pair_id, iteration))
            if not row:
                continue
            seeds = row_seeds(row)
            if seed_slot > len(seeds):
                continue
            seed = seeds[seed_slot - 1]
            job_key = f"{row['pair_id']}_{row['edit_slug']}_{row['batch']}_v{row['prompt_iteration']:02d}_seed{seed}"
            out_subdir = f"concat_{row['pair_id']}_{row['edit_slug']}/{row['batch']}_v{row['prompt_iteration']:02d}/seed_{seed}"
            jobs.append({
                **row,
                'prompt_index': prompt_index_by_key[(pair_id, iteration)],
                'total_prompts': len(prompt_rows),
                'seed_slot': seed_slot,
                'seed': seed,
                'job_id': job_key,
                'out_subdir': out_subdir,
                'prompt_prefix': prompt_prefix(row['prompt']),
            })

jobs_path.parent.mkdir(parents=True, exist_ok=True)
tmp_jobs_path = jobs_path.with_name(f'{jobs_path.name}.tmp.{__import__("os").getpid()}')
with tmp_jobs_path.open('w', encoding='utf-8') as f:
    for job in jobs:
        f.write(json.dumps(job, ensure_ascii=False) + '\n')
__import__('os').replace(tmp_jobs_path, jobs_path)

ids = sorted({r['pair_id'] for r in prompt_rows})
print(f'[build_jobs] prompts={len(prompt_rows)} seeds_per_prompt={len(jobs)//len(prompt_rows)} jobs={len(jobs)} ids={" ".join(ids)}')
expected_prompts_env = int(__import__('os').environ.get('EXPECTED_PROMPTS', '0') or '0')
if expected_prompts_env and len(prompt_rows) != expected_prompts_env:
    print(f'[build_jobs] WARNING: expected {expected_prompts_env} prompt rows, found {len(prompt_rows)}. Script will run/refuse according to ALLOW_PARTIAL.', file=sys.stderr)
BUILDJOBSPY
}

json_get() {
  local line="$1"
  local key="$2"
  "$PYTHON_BIN" -c 'import json,sys; print(json.loads(sys.argv[1]).get(sys.argv[2], ""))' "$line" "$key"
}

lock_is_stale() {
  local lock_path="$1"
  local now hb_mtime age owner_file owner_host owner_pid owner_slurm current_host
  owner_file="$lock_path/owner.env"
  current_host="$(hostname)"

  if [[ ! -d "$lock_path" ]]; then
    return 0
  fi

  if [[ -f "$lock_path/heartbeat" ]]; then
    now=$(date +%s)
    hb_mtime=$(stat -c %Y "$lock_path/heartbeat" 2>/dev/null || echo 0)
    age=$(( now - hb_mtime ))
    if (( age > LEASE_STALE_SECONDS )); then
      echo "[lock] stale heartbeat age=${age}s path=$lock_path"
      return 0
    fi
  elif [[ -f "$owner_file" ]]; then
    now=$(date +%s)
    hb_mtime=$(stat -c %Y "$owner_file" 2>/dev/null || echo 0)
    age=$(( now - hb_mtime ))
    if (( age > LEASE_STALE_SECONDS )); then
      echo "[lock] stale owner age=${age}s path=$lock_path"
      return 0
    fi
  fi

  if [[ -f "$owner_file" ]]; then
    owner_host=$(awk -F= '$1=="host"{print $2}' "$owner_file" 2>/dev/null || true)
    owner_pid=$(awk -F= '$1=="pid"{print $2}' "$owner_file" 2>/dev/null || true)
    owner_slurm=$(awk -F= '$1=="slurm_job_id"{print $2}' "$owner_file" 2>/dev/null || true)
    if [[ -n "$owner_host" && -n "$owner_pid" && "$owner_host" == "$current_host" ]]; then
      if ! kill -0 "$owner_pid" 2>/dev/null; then
        echo "[lock] stale dead local pid=$owner_pid path=$lock_path"
        return 0
      fi
    fi
    if [[ -n "$owner_slurm" && "$owner_slurm" != "none" ]] && command -v squeue >/dev/null 2>&1; then
      if ! squeue -h -j "$owner_slurm" >/dev/null 2>&1 || [[ -z "$(squeue -h -j "$owner_slurm" 2>/dev/null)" ]]; then
        echo "[lock] stale missing slurm_job_id=$owner_slurm path=$lock_path"
        return 0
      fi
    fi
  fi

  return 1
}

claim_lock() {
  local lock_path="$1"
  if mkdir "$lock_path" 2>/dev/null; then
    return 0
  fi
  if lock_is_stale "$lock_path"; then
    rm -rf "$lock_path"
    mkdir "$lock_path" 2>/dev/null && return 0
  fi
  return 1
}

start_heartbeat() {
  local lock_path="$1"
  (
    while true; do
      date +%s > "$lock_path/heartbeat"
      sleep "$HEARTBEAT_SECONDS"
    done
  ) &
  echo $!
}

find_generated_output() {
  local line="$1"
  "$PYTHON_BIN" - "$line" "$ECHOMOTION/outputs/motion_to_video" <<'FINDOUTPY'
import json
import sys
from pathlib import Path
job = json.loads(sys.argv[1])
out_dir = Path(sys.argv[2])
pattern = f"_seed42_motion_to_video{job['seed']}_{job['motion_basename']}_{job['prompt_prefix']}*.mp4"
from glob import escape
hits = sorted(out_dir.glob(escape(pattern[:-5]) + "*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
print(hits[0] if hits else '')
FINDOUTPY
}

postprocess_job() {
  local line="$1"
  local job_id out_subdir split_frame src tgt sbs full raw_full
  local source_start source_end target_start target_end source_vf target_vf
  job_id=$(json_get "$line" job_id)
  out_subdir=$(json_get "$line" out_subdir)
  split_frame=$(json_get "$line" split_frame)
  source_start=$(json_get "$line" source_visible_start_frame)
  source_end=$(json_get "$line" source_visible_end_frame)
  target_start=$(json_get "$line" target_visible_start_frame)
  target_end=$(json_get "$line" target_visible_end_frame)
  full="$OUT_DIR/$out_subdir/${job_id}_source-target.mp4"
  raw_full="$OUT_DIR/$out_subdir/${job_id}_raw-with-buffers.mp4"
  src="$OUT_DIR/$out_subdir/${job_id}_source.mp4"
  tgt="$OUT_DIR/$out_subdir/${job_id}_target.mp4"
  sbs="$OUT_DIR/$out_subdir/${job_id}_side-by-side.mp4"

  if [[ ! -s "$raw_full" && -s "$full" ]]; then
    raw_full="$full"
  fi

  if [[ -n "$source_start" && -n "$source_end" && "$source_start" != "None" && "$source_end" != "None" ]]; then
    source_vf="trim=start_frame=${source_start}:end_frame=${source_end},setpts=PTS-STARTPTS"
  else
    source_vf="trim=start_frame=0:end_frame=${split_frame},setpts=PTS-STARTPTS"
  fi
  if [[ -n "$target_start" && "$target_start" != "None" ]]; then
    if [[ -n "$target_end" && "$target_end" != "None" ]]; then
      target_vf="trim=start_frame=${target_start}:end_frame=${target_end},setpts=PTS-STARTPTS"
    else
      target_vf="trim=start_frame=${target_start},setpts=PTS-STARTPTS"
    fi
  else
    target_vf="trim=start_frame=${split_frame},setpts=PTS-STARTPTS"
  fi

  if [[ ! -s "$src" ]]; then
    "$FFMPEG_BIN" -nostdin -hide_banner -loglevel error -y -i "$raw_full" \
      -vf "$source_vf" \
      -an -c:v libx264 -crf "$CRF" -pix_fmt yuv420p "$src"
  fi
  if [[ ! -s "$tgt" ]]; then
    "$FFMPEG_BIN" -nostdin -hide_banner -loglevel error -y -i "$raw_full" \
      -vf "$target_vf" \
      -an -c:v libx264 -crf "$CRF" -pix_fmt yuv420p "$tgt"
  fi
  if [[ ! -s "$full" || "$raw_full" == "$full" ]]; then
    "$FFMPEG_BIN" -nostdin -hide_banner -loglevel error -y -i "$src" -i "$tgt" \
      -filter_complex '[0:v]setpts=PTS-STARTPTS[v0];[1:v]setpts=PTS-STARTPTS[v1];[v0][v1]concat=n=2:v=1:a=0[v]' \
      -map '[v]' -an -c:v libx264 -crf "$CRF" -pix_fmt yuv420p -movflags +faststart "$full"
  fi
  if [[ ! -s "$sbs" ]]; then
    "$FFMPEG_BIN" -nostdin -hide_banner -loglevel error -y -i "$src" -i "$tgt" \
      -filter_complex '[0:v]setpts=PTS-STARTPTS[left];[1:v]setpts=PTS-STARTPTS[right];[left][right]hstack=inputs=2[v]' \
      -map '[v]' -an -c:v libx264 -crf "$CRF" -pix_fmt yuv420p "$sbs"
  fi
}

run_one_job() {
  local line="$1"
  local gpu="$2"
  local idx="$3"
  local total="$4"
  local job_id out_subdir job_dir prompt motion seed frames width height steps full raw_full ckpt done_marker fail_marker log generated rel_motion

  job_id=$(json_get "$line" job_id)
  out_subdir=$(json_get "$line" out_subdir)
  prompt=$(json_get "$line" prompt)
  motion=$(json_get "$line" input_motion)
  seed=$(json_get "$line" seed)
  frames=$(json_get "$line" frames)
  width=$(json_get "$line" width)
  height=$(json_get "$line" height)
  steps=$(json_get "$line" steps)

  job_dir="$OUT_DIR/$out_subdir"
  mkdir -p "$job_dir"
  full="$job_dir/${job_id}_source-target.mp4"
  raw_full="$job_dir/${job_id}_raw-with-buffers.mp4"
  ckpt="$job_dir/${job_id}_denoise_ckpt.pt"
  log="$LOG_DIR/${job_id}.log"
  done_marker="$STATUS_DIR/${job_id}.done"
  fail_marker="$STATUS_DIR/${job_id}.failed"

  if [[ -s "$full" && -s "$job_dir/${job_id}_source.mp4" && -s "$job_dir/${job_id}_target.mp4" && -s "$job_dir/${job_id}_side-by-side.mp4" ]]; then
    touch "$done_marker"
    echo "[$idx/$total][gpu $gpu] skip done $job_id"
    return 0
  fi

  local lock_path="$LOCK_DIR/${job_id}.lock"
  if ! claim_lock "$lock_path"; then
    echo "[$idx/$total][gpu $gpu] skip claimed $job_id"
    return 0
  fi
  {
    echo "created_at=$(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "host=$(hostname)"
    echo "pid=$$"
    echo "slurm_job_id=${SLURM_JOB_ID:-none}"
    echo "gpu=$gpu"
    echo "idx=$idx"
  } > "$lock_path/owner.env"
  date +%s > "$lock_path/heartbeat"
  local heartbeat_pid
  (
    while true; do
      date +%s > "$lock_path/heartbeat"
      sleep "$HEARTBEAT_SECONDS"
    done
  ) &
  heartbeat_pid=$!
  trap 'kill "$heartbeat_pid" 2>/dev/null || true; rm -rf "$lock_path"' RETURN

  if [[ -s "$full" && -s "$job_dir/${job_id}_source.mp4" && -s "$job_dir/${job_id}_target.mp4" && -s "$job_dir/${job_id}_side-by-side.mp4" ]]; then
    touch "$done_marker"
    echo "[$idx/$total][gpu $gpu] skip done after claim $job_id"
    kill "$heartbeat_pid" 2>/dev/null || true
    rm -rf "$lock_path"
    trap - RETURN
    return 0
  fi

  rm -f "$fail_marker"
  echo "[$idx/$total][gpu $gpu] start $job_id" | tee -a "$log"

  if [[ ! -s "$raw_full" && ! -s "$full" ]]; then
    generated=$(find_generated_output "$line")
    if [[ -n "$generated" && -s "$generated" ]]; then
      "$FFMPEG_BIN" -nostdin -hide_banner -loglevel error -y -i "$generated" \
        -c:v libx264 -crf "$CRF" -pix_fmt yuv420p -movflags +faststart "$raw_full"
      rm -f "$generated"
    else
      rel_motion="$motion"
    if [[ "$motion" == "$ECHOMOTION"/* ]]; then
      rel_motion="${motion#$ECHOMOTION/}"
    fi
    (
      cd "$ECHOMOTION"
      CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$GENERATE_PY" \
        --sample_mode motion_to_video \
        --seed "$seed" \
        --frames "$frames" \
        --height "$height" \
        --width "$width" \
        --steps "$steps" \
        --input_motion "$rel_motion" \
        --prompt "$prompt" \
        --denoise_checkpoint "$ckpt" \
        --denoise_checkpoint_interval "$DENOISE_CKPT_INTERVAL"
    ) < /dev/null 2>&1 | tee -a "$log"

      generated=$(find_generated_output "$line")
      if [[ -z "$generated" || ! -s "$generated" ]]; then
        echo "[$idx/$total][gpu $gpu] ERROR generated output not found for $job_id" | tee -a "$log"
        touch "$fail_marker"
        return 1
      fi
      "$FFMPEG_BIN" -nostdin -hide_banner -loglevel error -y -i "$generated" \
        -c:v libx264 -crf "$CRF" -pix_fmt yuv420p -movflags +faststart "$raw_full"
      rm -f "$generated"
    fi
  fi

  postprocess_job "$line" 2>&1 | tee -a "$log"
  touch "$done_marker"
  kill "$heartbeat_pid" 2>/dev/null || true
  rm -rf "$lock_path"
  trap - RETURN
  echo "[$idx/$total][gpu $gpu] done $job_id" | tee -a "$log"
}

worker() {
  local worker_idx="$1"
  local gpu="$2"
  local total_workers="$3"
  local total_jobs="$4"
  local line_no=0
  local ran=0
  sleep $(( worker_idx * STAGGER_SECONDS ))
  while IFS= read -r line; do
    line_no=$((line_no + 1))
    if [[ "${CLAIM_ALL:-0}" != "1" ]]; then
      if (( (line_no - 1) % total_workers != worker_idx )); then
        continue
      fi
    fi
    ran=$((ran + 1))
    run_one_job "$line" "$gpu" "$line_no" "$total_jobs"
  done < "$JOBS_JSONL"
  echo "[worker $worker_idx gpu $gpu] finished assigned jobs: $ran"
}

build_jobs
TOTAL_JOBS=$(wc -l < "$JOBS_JSONL" | tr -d ' ')
TOTAL_PROMPTS=$("$PYTHON_BIN" -c 'import json,sys; print(len({(json.loads(line)["batch"], json.loads(line)["pair_id"], json.loads(line)["prompt_iteration"]) for line in open(sys.argv[1], encoding="utf-8") if line.strip()}))' "$JOBS_JSONL")
if [[ "$TOTAL_JOBS" -lt 1 ]]; then
  echo "No jobs to run." >&2
  exit 1
fi

if [[ "$EXPECTED_PROMPTS" != "0" && "$TOTAL_PROMPTS" != "$EXPECTED_PROMPTS" && "$ALLOW_PARTIAL" != "1" ]]; then
  echo "[launch] refusing partial batch: prompts=$TOTAL_PROMPTS expected=$EXPECTED_PROMPTS. Wait for preprocessing to finish, or set ALLOW_PARTIAL=1." >&2
  echo "[launch] wrote $JOBS_JSONL for inspection." >&2
  exit 2
fi

printf '[launch] out_dir=%s\n' "$OUT_DIR"
printf '[launch] prompts=%s jobs=%s gpus=%s stagger=%ss crf=%s\n' "$TOTAL_PROMPTS" "$TOTAL_JOBS" "${GPU_ARRAY[*]}" "$STAGGER_SECONDS" "$CRF"
if [[ "${BUILD_ONLY:-0}" == "1" ]]; then
  echo "[build_only] wrote $JOBS_JSONL"
  exit 0
fi

pids=()
for i in "${!GPU_ARRAY[@]}"; do
  worker "$i" "${GPU_ARRAY[$i]}" "${#GPU_ARRAY[@]}" "$TOTAL_JOBS" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

DONE_COUNT=$(find "$STATUS_DIR" -name '*.done' | wc -l | tr -d ' ')
FAIL_COUNT=$(find "$STATUS_DIR" -name '*.failed' | wc -l | tr -d ' ')
printf '[complete] done=%s failed=%s total=%s\n' "$DONE_COUNT" "$FAIL_COUNT" "$TOTAL_JOBS"
exit "$status"
