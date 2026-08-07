#!/usr/bin/env python3
"""Evaluate EchoMotion side-by-side MP4s with Gemini and bucket outputs.

Default mode is calibration: every video is scored, copied into a provisional
accept/manual_review/reject folder, and all raw scores are saved to JSONL so
thresholds can be changed later without re-calling Gemini.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path('/home/jn576/SVGVideo')
ENV_PATH = ROOT / '.env'
DEFAULT_INPUT = ROOT / 'EchoMotion/outputs/motion_to_video/preprocess_batch_007_echomotion_50x3x2_preroll8_8'
DEFAULT_OUTPUT = ROOT / 'EchoMotion/outputs/motion_to_video/preprocess_batch_007_gemini_filter_calibration_50'

SCORE_KEYS = [
    'anatomical_plausibility_body_integrity',
    'motion_realism',
    'global_temporal_instability',
    'hand_local_instability',
    'body_proportion_unrealism',
    'framing_body_visibility_failure',
]

EVALUATION_PROMPT = """You are evaluating EchoMotion photorealistic human-motion videos. You will receive the source video, the target video, and a side-by-side source-target comparison for the same generated example. Use the source and target videos to inspect details at larger scale, and use the side-by-side video to compare both outputs and catch temporal or structural failures that may be easier to notice in comparison. Do not evaluate whether a text edit instruction was followed. Focus only on visual and motion quality.

Return only valid JSON with this exact schema:
{
  "scores": {
    "anatomical_plausibility_body_integrity": <integer 1-10>,
    "motion_realism": <integer 1-10>,
    "global_temporal_instability": <integer 1-10>,
    "hand_local_instability": <integer 1-10>,
    "body_proportion_unrealism": <integer 1-10>,
    "framing_body_visibility_failure": <integer 1-10>
  },
  "review_confidence": <number 0-1>,
  "short_rationale": "<one or two concise sentences>",
  "notable_failure_modes": ["<short labels, or empty array>"]
}

Scoring questions:

1. Anatomical plausibility and body integrity
How negatively impactful are anatomically infeasible or structurally broken body appearances in the source and/or target video? Examples include impossible joint bending, severely twisted limbs, missing or extra major body parts, duplicated body regions, collapsed torso/head shape, or body parts merging unnaturally. Score 1-10, where 1 means no noticeable anatomical issue and 10 means severe structural failure.

2. Motion realism
How negatively impactful are unrealistic motion dynamics in the source and/or target video? Examples include movements that appear unnaturally sharp, overly fast, physically implausible, jittery, disconnected from normal body mechanics, or body parts interacting unnaturally with each other, such as passing through, sticking to, or fusing with one another. Score 1-10, where 1 means natural motion and 10 means severely unrealistic motion.

3. Global temporal instability / overall flickering
How prominent is whole-video visual instability? Examples include lighting jumps, identity shifts, background flicker, full-body texture flicker, sudden color changes, or frame-to-frame visual popping affecting the person or scene broadly. Score 1-10, where 1 means stable and 10 means severe global flickering/instability.

4. Hand-local instability / hand flickering
How intense are artifacts specifically around the hands, fingers, wrists, or nearby forearms? Examples include finger melting, hand shape popping, unstable wrist connections, hand jitter, extra/missing fingers, or local hand texture flicker. Score 1-10, where 1 means stable/realistic hands and 10 means severe hand instability.

5. Body proportion realism
How unrealistic are the body proportions throughout the video? Examples include unusually stretched torso, shortened legs, distorted head size, inconsistent limb length, or proportions changing unnaturally over time. Score 1-10, where 1 means realistic proportions and 10 means severely unrealistic proportions.

6. Framing and body visibility
How well does the video keep the important body parts visible throughout the source and target motions? Important regions include the head, torso, upper arms, hands when relevant, upper legs, and feet when relevant to the motion. Score 1-10, where 1 means the relevant body parts remain clearly in frame and 10 means major relevant body parts are cropped or frequently lost.

Use this score anchor for every 1-10 category:
1 = perfect or near-perfect; no visible issue after careful inspection.
2 = extremely minor issue; barely noticeable and not distracting.
3 = minor issue; noticeable on inspection but unlikely to affect benchmark usability.
4 = mild-to-moderate issue; visible enough that a human reviewer should check it.
5 = moderate issue; distracting or clearly imperfect, but not automatically unusable.
6 = moderately serious issue; likely unsuitable unless the rest of the video is strong.
7 = serious issue; probably reject, but not catastrophic.
8 = very serious issue; reject unless there is an exceptional reason to keep it.
9 = severe issue; clearly unusable for a benchmark dataset.
10 = catastrophic failure; structurally broken, unreadable, or unusable.

Use the full 1-10 range when appropriate. Be strict enough to identify unusable benchmark examples. A score of 1 should be rare and reserved for genuinely perfect or near-perfect behavior in that category. Minor imperfections should still receive 2 or 3 rather than 1.
"""

TEMPORAL_AUDIT_APPENDIX = """

Additional temporal audit instruction: inspect the beginning, middle, and especially the final second of each video. If a subject becomes structurally distorted, performs a physically impossible movement, collapses, flickers, or visually breaks near the end, the relevant category score should reflect that worst visible moment rather than the average quality of the whole video.
"""

STRICT_FAILURE_FLOORS_APPENDIX = """

Additional strict failure-floor instruction: apply these high-score floors when a failure is clearly visible at any point, including brief late-video failures that would make the example unsuitable for a benchmark viewer. Do not give a 7+ score for small imperfections; reserve it for failures that a careful reviewer would likely flag as damaging to dataset quality. If major body parts visibly merge, fuse, pass through each other, collapse into each other, or become structurally unreadable, anatomical_plausibility_body_integrity should usually be 8 or higher. If the body dynamics become physically implausible, disconnected from normal mechanics, or dominated by sudden unnatural acceleration, motion_realism should usually be 7 or higher. If broad identity, lighting, background, texture, or full-body appearance flickers, flashes, swaps, or pulses strongly enough that the viewer's attention is pulled away from the motion itself, global_temporal_instability should usually be 7 or higher. If hands, fingers, wrists, or nearby forearms repeatedly melt, pop, duplicate, disappear, detach, jitter, or change shape so severely that hand/arm motion can no longer be trusted, hand_local_instability should usually be 7 or higher. If body proportions become obviously nonhuman, fluctuate over time, or make the camera/body geometry look seriously wrong rather than merely imperfect, body_proportion_unrealism should usually be 7 or higher. If the crop prevents a reviewer from reliably evaluating the motion because important motion-relevant body regions are cut off, frequently leave the frame, or are missing during key action moments, framing_body_visibility_failure should usually be 7 or higher.
"""


CATEGORY_VALUES = {'acceptable', 'borderline', 'auto_reject'}

CATEGORICAL_EVALUATION_PROMPT = """You are evaluating EchoMotion photorealistic human-motion videos. You will receive the source video, the target video, and a side-by-side source-target comparison for the same generated example. Use the source and target videos to inspect details at larger scale, and use the side-by-side video to compare both outputs and catch temporal or structural failures that may be easier to notice in comparison. Do not evaluate whether a text edit instruction was followed. Focus only on visual and motion quality.

Return only valid JSON with this exact schema:
{
  "ratings": {
    "anatomical_plausibility_body_integrity": "acceptable|borderline|auto_reject",
    "motion_realism": "acceptable|borderline|auto_reject",
    "global_temporal_instability": "acceptable|borderline|auto_reject",
    "hand_local_instability": "acceptable|borderline|auto_reject",
    "body_proportion_unrealism": "acceptable|borderline|auto_reject",
    "framing_body_visibility_failure": "acceptable|borderline|auto_reject"
  },
  "review_confidence": <number 0-1>,
  "short_rationale": "<one or two concise sentences>",
  "notable_failure_modes": ["<short labels, or empty array>"]
}

Use exactly these three labels:
- acceptable: clean enough for benchmark use in this category. Minor imperfections may exist, but they do not meaningfully damage interpretation of the video.
- borderline: visibly imperfect and worth human review, but not clearly unusable by itself.
- auto_reject: severe enough that this category alone may make the video unsuitable for a benchmark dataset.

Evaluation categories:

1. Anatomical plausibility and body integrity
Judge anatomically infeasible or structurally broken body appearances. Auto-reject-level issues include impossible joint bending, severely twisted limbs, missing or extra major body parts, duplicated body regions, collapsed torso/head shape, or body parts merging, fusing, or passing through one another in a way that makes the body structurally untrustworthy. If body parts visibly fuse, merge, intersect, or phase through each other, this can be marked auto_reject under anatomical_plausibility_body_integrity even if the main problem appears during motion.

2. Motion realism
Judge whether the body dynamics look physically plausible. Auto-reject-level issues include movement that becomes mechanically impossible, wildly unstable, disconnected from normal body mechanics, or dominated by sudden unnatural acceleration, severe jitter, or body parts interacting unnaturally with each other. If body parts fuse, merge, intersect, stick together, or phase through each other during movement, this can be marked auto_reject under motion_realism even if it could also be considered an anatomy failure.

3. Global temporal instability / overall flickering
Judge whole-video visual stability. Auto-reject-level issues include broad identity shifts, lighting flashes, background flicker, full-body texture popping, sudden color changes, or scene-wide instability that distracts from evaluating the motion.

4. Hand-local instability / hand flickering
Judge artifacts around the hands, fingers, wrists, and nearby forearms. Auto-reject-level issues include hands/fingers repeatedly melting, popping, duplicating, disappearing, detaching, jittering, or changing shape so severely that hand or arm motion can no longer be trusted.

5. Body proportion realism
Judge whether body proportions remain human and stable. Auto-reject-level issues include obviously nonhuman proportions, strongly stretched torso, severely shortened legs, distorted head/body scale, inconsistent limb length, or proportion changes over time that make the camera/body geometry seriously wrong.

6. Framing and body visibility
Judge whether important motion-relevant body parts remain visible. Auto-reject-level issues include crops that prevent reliable evaluation because the head, torso, arms/hands, legs, or feet are cut off, frequently leave the frame, or are missing during key action moments.

Inspect the beginning, middle, and final second of each video. If a failure mode would make a careful human reviewer mark any category as reject, label at least one relevant category auto_reject; exact category choice matters less than recognizing the severe failure. Do not downgrade severe failures to borderline just because the rest of the video is clean; a major issue anywhere in the video should determine the relevant category label. Be strict about severe failures, but do not mark auto_reject for small imperfections."""


def load_env_key(env_path: Path, key: str) -> str:
    if key in os.environ and os.environ[key].strip():
        return os.environ[key].strip()
    if env_path.exists():
        for line in env_path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            if k.strip() == key:
                return v.strip().strip('"').strip("'")
    raise SystemExit(f'Missing {key}; set it in environment or {env_path}')


def text_part(text: str) -> dict[str, str]:
    return {'text': text}


def media_part(path: Path) -> dict[str, Any]:
    mime = mimetypes.guess_type(str(path))[0]
    if not mime:
        mime = 'video/mp4' if path.suffix.lower() == '.mp4' else 'application/octet-stream'
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    return {'inline_data': {'mime_type': mime, 'data': data}}




def run_ffmpeg(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def gemini_generate_json(api_key: str, model: str, parts: list[dict[str, Any]], retries: int, temperature: float) -> tuple[dict[str, Any], dict[str, Any]]:
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}'
    payload = {
        'contents': [{'role': 'user', 'parts': parts}],
        'generationConfig': {
            'temperature': temperature,
            'responseMimeType': 'application/json',
        },
    }
    data = json.dumps(payload).encode('utf-8')
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=360) as response:
                body = json.loads(response.read().decode('utf-8'))
            texts: list[str] = []
            for cand in body.get('candidates', []):
                for part in cand.get('content', {}).get('parts', []):
                    if 'text' in part:
                        texts.append(str(part['text']))
            if not texts:
                raise RuntimeError(f'Gemini returned no text: {json.dumps(body)[:1000]}')
            return json.loads('\n'.join(texts)), body.get('usageMetadata', {})
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode('utf-8', errors='replace')[:1200]
            last_error = RuntimeError(f'HTTP {exc.code} {exc.reason}: {msg}')
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= retries:
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_error = exc
            if attempt >= retries:
                break
        wait = min(60, 4 * (attempt + 1))
        print(f'[gemini:{model}] retrying in {wait}s after error: {last_error}', flush=True)
        time.sleep(wait)
    raise RuntimeError(f'Gemini request failed for {model}: {last_error}')


def parse_video_name(path: Path) -> dict[str, str]:
    name = path.name
    m = re.match(r'^(?P<pair_id>\d{6})_(?P<rest>.+?)_preprocess_batch_.+?_(?P<variant>v\d{2})_seed(?P<seed>\d+)_side-by-side\.mp4$', name)
    if not m:
        # Fallback from parent dirs.
        pair = name[:6] if re.match(r'^\d{6}', name) else 'unknown'
        variant = next((part for part in path.parts if re.fullmatch(r'.*_v\d{2}', part)), '')
        seed = next((part.replace('seed_', '') for part in path.parts if part.startswith('seed_')), '')
        return {'pair_id': pair, 'edit_slug': 'unknown', 'variant': variant[-3:] if variant else '', 'seed': seed}
    return m.groupdict() | {'edit_slug': m.group('rest')}


def side_by_side_sort_key(path: Path) -> tuple[str, int, int, str]:
    meta = parse_video_name(path)
    v = int(meta['variant'].lstrip('v') or 99) if meta.get('variant') else 99
    seed = int(meta['seed'] or 0)
    return (meta['pair_id'], v, seed, str(path))


def select_first_per_motion(input_dir: Path, limit: int) -> list[Path]:
    chosen: dict[str, Path] = {}
    for path in sorted(input_dir.rglob('*_side-by-side.mp4'), key=side_by_side_sort_key):
        meta = parse_video_name(path)
        pair_id = meta['pair_id']
        if pair_id == 'unknown' or pair_id in chosen:
            continue
        chosen[pair_id] = path
        if len(chosen) >= limit:
            break
    return list(chosen.values())



def companion_videos(side_by_side: Path) -> tuple[Path | None, Path | None]:
    name = side_by_side.name
    if not name.endswith('_side-by-side.mp4'):
        return None, None
    stem = name[:-len('_side-by-side.mp4')]
    source = side_by_side.with_name(stem + '_source.mp4')
    target = side_by_side.with_name(stem + '_target.mp4')
    return (source if source.exists() else None, target if target.exists() else None)



def ensure_end_clip(video: Path, evidence_dir: Path, seconds: float) -> Path:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    out = evidence_dir / f'{video.stem}_last{str(seconds).replace(".", "p")}s.mp4'
    if out.exists() and out.stat().st_size > 0:
        return out
    run_ffmpeg([
        'ffmpeg', '-y', '-sseof', f'-{seconds}', '-i', str(video),
        '-vf', 'fps=12,scale=832:-2', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', str(out),
    ])
    return out


def ensure_end_sheet(video: Path, evidence_dir: Path, seconds: float) -> Path:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    out = evidence_dir / f'{video.stem}_last{str(seconds).replace(".", "p")}s_sheet.jpg'
    if out.exists() and out.stat().st_size > 0:
        return out
    run_ffmpeg([
        'ffmpeg', '-y', '-sseof', f'-{seconds}', '-i', str(video),
        '-vf', 'fps=4,scale=416:-2,tile=4x2', '-frames:v', '1', '-q:v', '3', str(out),
    ])
    return out


def add_media_evidence(parts: list[dict[str, Any]], label: str, path: Path | None) -> None:
    if path and path.exists():
        parts.append(text_part(label))
        parts.append(media_part(path))

def normalize_common_result_fields(result: dict[str, Any]) -> dict[str, Any]:
    conf = result.get('review_confidence')
    if not isinstance(conf, (int, float)) or not (0 <= float(conf) <= 1):
        raise ValueError(f'invalid review_confidence={conf!r}')
    result['review_confidence'] = float(conf)
    result['short_rationale'] = str(result.get('short_rationale', ''))[:1000]
    if not isinstance(result.get('notable_failure_modes'), list):
        result['notable_failure_modes'] = []
    result['notable_failure_modes'] = [str(x)[:80] for x in result['notable_failure_modes'][:12]]
    return result


def validate_numeric_result(result: dict[str, Any]) -> dict[str, Any]:
    scores = result.get('scores')
    if not isinstance(scores, dict):
        raise ValueError('missing scores object')
    clean_scores: dict[str, int] = {}
    for key in SCORE_KEYS:
        val = scores.get(key)
        if not isinstance(val, int) or not (1 <= val <= 10):
            raise ValueError(f'invalid score {key}={val!r}')
        clean_scores[key] = val
    result['scores'] = clean_scores
    return normalize_common_result_fields(result)


def validate_categorical_result(result: dict[str, Any]) -> dict[str, Any]:
    ratings = result.get('ratings')
    if not isinstance(ratings, dict):
        raise ValueError('missing ratings object')
    clean_ratings: dict[str, str] = {}
    for key in SCORE_KEYS:
        val = ratings.get(key)
        if not isinstance(val, str):
            raise ValueError(f'invalid rating {key}={val!r}')
        val = val.strip().lower().replace('-', '_').replace(' ', '_')
        if val not in CATEGORY_VALUES:
            raise ValueError(f'invalid rating {key}={val!r}')
        clean_ratings[key] = val
    result['ratings'] = clean_ratings
    return normalize_common_result_fields(result)


def decide_numeric_bucket(result: dict[str, Any], args: argparse.Namespace) -> str:
    scores = result['scores']
    max_score = max(scores.values())
    avg_score = sum(scores.values()) / len(scores)
    conf = result['review_confidence']
    if max_score >= args.reject_any_score_ge:
        return 'reject'
    if conf < args.manual_confidence_below:
        return 'manual_review'
    if args.accept_average_score_le is not None:
        if avg_score <= args.accept_average_score_le and max_score <= args.accept_max_score_le:
            return 'accept'
    elif max_score <= args.accept_all_scores_le:
        return 'accept'
    return 'manual_review'


def decide_categorical_bucket(result: dict[str, Any], args: argparse.Namespace) -> str:
    ratings = result['ratings']
    counts = {label: sum(1 for val in ratings.values() if val == label) for label in CATEGORY_VALUES}
    if counts['auto_reject'] >= args.categorical_autoreject_count_ge:
        return 'autoreject'
    if counts['borderline'] >= args.categorical_borderline_autoreject_ge:
        return 'autoreject'
    if counts['borderline'] >= args.categorical_borderline_manual_review_ge:
        return 'manual_review'
    if result['review_confidence'] < args.manual_confidence_below:
        return 'autoreject' if args.categorical_low_confidence_autoreject else 'manual_review'
    return 'pass'


def copy_video(src: Path, bucket_dir: Path, bucket_names: list[str]) -> Path:
    # Keep bucket folders mutually exclusive for a given filename. This matters
    # when thresholds/schema change and the same video is re-bucketed.
    output_dir = bucket_dir.parent
    for other in bucket_names:
        other_path = output_dir / other / src.name
        if other_path.exists() and other_path.parent != bucket_dir:
            other_path.unlink()
    bucket_dir.mkdir(parents=True, exist_ok=True)
    dst = bucket_dir / src.name
    if not dst.exists() or src.stat().st_size != dst.stat().st_size:
        shutil.copy2(src, dst)
    return dst



def hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def categorical_counts(result: dict[str, Any]) -> dict[str, int]:
    ratings = result.get('ratings') or {}
    return {
        'auto_reject_count': sum(1 for v in ratings.values() if v == 'auto_reject'),
        'borderline_count': sum(1 for v in ratings.values() if v == 'borderline'),
        'acceptable_count': sum(1 for v in ratings.values() if v == 'acceptable'),
    }


def organized_bucket_name(row: dict[str, Any], rating_mode: str) -> str:
    bucket = row.get('bucket')
    if rating_mode != 'categorical':
        return str(bucket or 'manual_review')
    counts = categorical_counts(row.get('result') or {})
    if bucket == 'autoreject' or counts['auto_reject_count'] > 0:
        return 'autoreject'
    if bucket == 'manual_review' or counts['borderline_count'] >= 3:
        return 'no-autoreject-at-least-3-borderline'
    return 'no-autoreject-at-most-2-borderline'


def organized_bucket_dir(output_dir: Path, row: dict[str, Any], rating_mode: str) -> Path:
    name = organized_bucket_name(row, rating_mode)
    if rating_mode == 'categorical' and name.startswith('no-autoreject'):
        return output_dir / 'pass' / name
    return output_dir / name


def seed_folder_label(side_by_side: Path) -> str:
    return side_by_side.name.removesuffix('_side-by-side.mp4')


def load_preprocess_rows(path: Path | None) -> dict[tuple[str, str], dict[str, Any]]:
    if not path or not path.exists():
        return {}
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pair_id = str(row.get('pair_id') or '')
        iteration = row.get('iteration')
        if pair_id and isinstance(iteration, int):
            out[(pair_id, f'v{iteration:02d}')] = row
    return out


def build_organized_metadata(row: dict[str, Any], dest_dir: Path, included_mp4s: list[Path], preprocess_rows: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    video = Path(row['video_path'])
    meta = row.get('metadata') or parse_video_name(video)
    pair_id = str(meta.get('pair_id') or video.name[:6])
    variant = str(meta.get('variant') or '')
    seed = str(meta.get('seed') or video.parent.name.removeprefix('seed_'))
    prep = preprocess_rows.get((pair_id, variant), {})
    result = row.get('result') or {}
    ratings = result.get('ratings') or {}
    counts = categorical_counts(result)
    final_bucket = organized_bucket_name(row, str(row.get('rating_mode') or row.get('evaluation_mode', {}).get('rating_mode') or 'categorical'))
    return {
        'motion_id': pair_id,
        'seed': seed,
        'variant': variant,
        'job_id': seed_folder_label(video),
        'source_seed_dir': str(video.parent),
        'organized_seed_dir': str(dest_dir),
        'included_mp4s': [str(p) for p in included_mp4s],
        'motionfix': {
            'edit_instruction': prep.get('edit_instruction'),
            'source_preview': prep.get('source_preview'),
            'target_preview': prep.get('target_preview'),
        },
        'echomotion': {
            'prompt_json_path': prep.get('prompt_json_path'),
            'detailed_prompt': (prep.get('prompt_result') or {}).get('prompt'),
            'prompt_result': prep.get('prompt_result'),
            'motion_info': prep.get('motion_info'),
        },
        'gemini_prompt_generation': {
            'gemini_instruction_path': prep.get('gemini_instruction_path'),
            'quota_fields': prep.get('quota_fields'),
            'quota_violations': prep.get('quota_violations'),
            'iteration_diversity_violations': prep.get('iteration_diversity_violations'),
            'quota_snapshot_after': prep.get('quota_snapshot_after'),
            'pair_diversity_snapshot_after': prep.get('pair_diversity_snapshot_after'),
        },
        'filtering': {
            'final_bucket': final_bucket,
            'original_bucket': row.get('bucket'),
            'final_verdict': 'autoreject' if final_bucket == 'autoreject' else 'pass',
            'ratings': ratings,
            'category_details': {k: ratings.get(k) for k in SCORE_KEYS},
            **counts,
            'has_autoreject': counts['auto_reject_count'] > 0,
            'has_at_least_3_borderline': counts['borderline_count'] >= 3,
            'review_confidence': result.get('review_confidence'),
            'short_rationale': result.get('short_rationale'),
            'notable_failure_modes': result.get('notable_failure_modes'),
            'model': row.get('model'),
            'thresholds': row.get('thresholds'),
            'evaluation_mode': row.get('evaluation_mode'),
            'usage_metadata': row.get('usage_metadata'),
            'elapsed_seconds': row.get('elapsed_seconds'),
            'created_at': row.get('created_at'),
            'raw_filter_row': row,
        },
    }


def compact_files(included_mp4s: list[str]) -> dict[str, str | None]:
    files: dict[str, str | None] = {
        'raw_with_buffers': None,
        'source_target': None,
        'source': None,
        'target': None,
        'side_by_side': None,
    }
    for item in included_mp4s:
        name = Path(item).name
        if name.endswith('_raw-with-buffers.mp4'):
            files['raw_with_buffers'] = item
        elif name.endswith('_source-target.mp4'):
            files['source_target'] = item
        elif name.endswith('_source.mp4'):
            files['source'] = item
        elif name.endswith('_target.mp4'):
            files['target'] = item
        elif name.endswith('_side-by-side.mp4'):
            files['side_by_side'] = item
    return files


def compact_prompt_summary(prompt_result: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(prompt_result, dict):
        return {}
    keep = [
        'selected_actor_identity',
        'selected_setting',
        'selected_clothing',
        'setting_family',
        'clothing_family',
        'is_fitness_setting',
        'is_activewear',
        'actor_appearance_family',
        'dominant_top_color',
        'dominant_bottom_color',
        'background_complexity',
        'stationary_background_items',
    ]
    return {k: prompt_result.get(k) for k in keep if k in prompt_result}


def compact_motion_info(motion_info: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(motion_info, dict):
        return {}
    keep = [
        'final_prepared_tensor',
        'frames',
        'raw_frames',
        'split_frame',
        'source_start_dup',
        'target_start_dup',
        'source_start_buffer',
        'target_start_buffer',
        'source_visible_start_frame',
        'source_visible_end_frame',
        'target_visible_start_frame',
        'target_visible_end_frame',
        'width',
        'height',
        'steps',
        'motion_format',
        'bbox',
    ]
    return {k: motion_info.get(k) for k in keep if k in motion_info}


def slim_organized_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    echomotion = metadata.get('echomotion') or {}
    prompt_result = echomotion.get('prompt_result')
    filtering = metadata.get('filtering') or {}
    slim_filtering = {
        'final_bucket': filtering.get('final_bucket'),
        'final_verdict': filtering.get('final_verdict'),
        'ratings': filtering.get('ratings'),
        'auto_reject_count': filtering.get('auto_reject_count'),
        'borderline_count': filtering.get('borderline_count'),
        'acceptable_count': filtering.get('acceptable_count'),
        'has_autoreject': filtering.get('has_autoreject'),
        'has_at_least_3_borderline': filtering.get('has_at_least_3_borderline'),
        'review_confidence': filtering.get('review_confidence'),
        'short_rationale': filtering.get('short_rationale'),
        'notable_failure_modes': filtering.get('notable_failure_modes'),
        'model': filtering.get('model'),
        'usage_metadata': filtering.get('usage_metadata'),
    }
    return {
        'motion_id': metadata.get('motion_id'),
        'seed': metadata.get('seed'),
        'variant': metadata.get('variant'),
        'job_id': metadata.get('job_id'),
        'files': compact_files(metadata.get('included_mp4s') or []),
        'motionfix': metadata.get('motionfix'),
        'echomotion': {
            'prompt_json_path': echomotion.get('prompt_json_path'),
            'detailed_prompt': echomotion.get('detailed_prompt'),
            'prompt_summary': compact_prompt_summary(prompt_result),
            'motion_info': compact_motion_info(echomotion.get('motion_info')),
        },
        'gemini_prompt_generation': {
            'gemini_instruction_path': (metadata.get('gemini_prompt_generation') or {}).get('gemini_instruction_path'),
            'quota_fields': (metadata.get('gemini_prompt_generation') or {}).get('quota_fields'),
            'quota_violations': (metadata.get('gemini_prompt_generation') or {}).get('quota_violations'),
            'iteration_diversity_violations': (metadata.get('gemini_prompt_generation') or {}).get('iteration_diversity_violations'),
        },
        'filtering': slim_filtering,
    }


def organize_filter_outputs(output_dir: Path, manifest_path: Path, rating_mode: str, preprocess_manifest: Path | None, keep_evidence: bool) -> None:
    if not manifest_path.exists():
        return
    preprocess_rows = load_preprocess_rows(preprocess_manifest)
    rows = [json.loads(l) for l in manifest_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    records: list[dict[str, Any]] = []
    full_records: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {}
    missing: list[dict[str, str]] = []
    for row in rows:
        if not row.get('video_path'):
            continue
        side_by_side = Path(row['video_path'])
        if not side_by_side.exists():
            missing.append({'video_path': str(side_by_side), 'reason': 'side_by_side_missing'})
            continue
        dest_dir = organized_bucket_dir(output_dir, row, rating_mode) / seed_folder_label(side_by_side)
        dest_dir.mkdir(parents=True, exist_ok=True)
        included: list[Path] = []
        for src in sorted(side_by_side.parent.glob('*.mp4')):
            dst = dest_dir / src.name
            hardlink_or_copy(src, dst)
            included.append(dst)
        full_metadata = build_organized_metadata(row, dest_dir, included, preprocess_rows)
        metadata = slim_organized_metadata(full_metadata)
        base_label = seed_folder_label(side_by_side)
        full_meta_path = dest_dir / f'{base_label}_metadata_full.json'
        full_meta_path.write_text(json.dumps(full_metadata, indent=2, ensure_ascii=False), encoding='utf-8')
        meta_path = dest_dir / f'{base_label}_metadata.json'
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
        records.append(metadata)
        full_records.append(full_metadata)
        bucket = full_metadata['filtering']['final_bucket']
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

    # Move sample folders under the pass/no-autoreject-at-most-2-borderline group if present.
    samples = output_dir / 'borderline_count_samples'
    if samples.exists():
        new_samples = output_dir / 'pass/no-autoreject-at-most-2-borderline/borderline_count_samples'
        if new_samples.exists():
            shutil.rmtree(new_samples)
        new_samples.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(samples), str(new_samples))

    if not keep_evidence:
        evidence = output_dir / 'evidence'
        if evidence.exists():
            shutil.rmtree(evidence)

    # Remove old flat bucket MP4 copies. Keep directories because categorical pass/autoreject now contain seed folders.
    for dirname in ['pass', 'manual_review', 'autoreject', 'accept', 'reject']:
        d = output_dir / dirname
        if not d.exists():
            continue
        for mp4 in d.glob('*.mp4'):
            mp4.unlink()
        if dirname == 'manual_review':
            try:
                d.rmdir()
            except OSError:
                pass

    with (output_dir / 'all_seed_metadata.jsonl').open('w', encoding='utf-8') as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    with (output_dir / 'all_seed_metadata_full.jsonl').open('w', encoding='utf-8') as f:
        for rec in full_records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    summary = {
        'evaluated_rows': len(rows),
        'organized_records': len(records),
        'bucket_counts': bucket_counts,
        'missing_seed_dirs': missing,
        'preprocess_manifest': str(preprocess_manifest) if preprocess_manifest else None,
        'metadata_files': {
            'slim_jsonl': str(output_dir / 'all_seed_metadata.jsonl'),
            'full_jsonl': str(output_dir / 'all_seed_metadata_full.jsonl'),
        },
    }
    (output_dir / 'organization_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[organize] records={len(records)} buckets={bucket_counts} summary={output_dir / "organization_summary.json"}', flush=True)


def load_existing_results(manifest_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not manifest_path.exists():
        return out
    for line in manifest_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row.get('video_path'))] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description='Evaluate EchoMotion side-by-side MP4s with Gemini and bucket them for filtering calibration.')
    ap.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT)
    ap.add_argument('--rating-mode', choices=['numeric', 'categorical'], default='numeric')
    ap.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument('--limit', type=int, default=50)
    ap.add_argument('--selection', choices=['first-per-motion', 'all'], default='first-per-motion')
    ap.add_argument('--model', default='gemini-3.5-flash-lite')
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--retries', type=int, default=3)
    ap.add_argument('--accept-all-scores-le', type=int, default=3)
    ap.add_argument('--accept-average-score-le', type=float, default=None)
    ap.add_argument('--accept-max-score-le', type=int, default=4)
    ap.add_argument('--reject-any-score-ge', type=int, default=8)
    ap.add_argument('--manual-confidence-below', type=float, default=0.65)
    ap.add_argument('--categorical-autoreject-count-ge', type=int, default=1)
    ap.add_argument('--categorical-borderline-autoreject-ge', type=int, default=999)
    ap.add_argument('--categorical-borderline-manual-review-ge', type=int, default=3)
    ap.add_argument('--categorical-low-confidence-autoreject', action='store_true')
    ap.add_argument('--include-side-by-side', action='store_true', default=True)
    ap.add_argument('--no-include-side-by-side', dest='include_side_by_side', action='store_false')
    ap.add_argument('--temporal-audit', action='store_true')
    ap.add_argument('--include-end-clips', action='store_true')
    ap.add_argument('--include-end-sheets', action='store_true')
    ap.add_argument('--strict-failure-floors', action='store_true')
    ap.add_argument('--end-seconds', type=float, default=1.5)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--preprocess-manifest', type=Path, default=None, help='Optional preprocess manifest.jsonl used to enrich per-seed metadata JSON files.')
    ap.add_argument('--keep-evidence', action='store_true', help='Keep temporary evidence clips/sheets instead of deleting them after organization.')
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bucket_names = ['pass', 'manual_review', 'autoreject'] if args.rating_mode == 'categorical' else ['accept', 'manual_review', 'reject']
    for bucket in bucket_names:
        (args.output_dir / bucket).mkdir(exist_ok=True)
    if args.rating_mode == 'categorical':
        (args.output_dir / 'pass/no-autoreject-at-most-2-borderline').mkdir(parents=True, exist_ok=True)
        (args.output_dir / 'pass/no-autoreject-at-least-3-borderline').mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / 'evaluation_manifest.jsonl'

    if args.selection == 'first-per-motion':
        videos = select_first_per_motion(args.input_dir, args.limit)
    else:
        videos = sorted(args.input_dir.rglob('*_side-by-side.mp4'), key=side_by_side_sort_key)[:args.limit]
    if not videos:
        raise SystemExit(f'No side-by-side videos found under {args.input_dir}')

    selected_path = args.output_dir / 'selected_videos.txt'
    selected_path.write_text('\n'.join(str(v) for v in videos) + '\n', encoding='utf-8')
    print(f'[select] videos={len(videos)} selection={args.selection} output={args.output_dir}', flush=True)

    existing = load_existing_results(manifest_path)
    api_key = '' if args.dry_run else load_env_key(ENV_PATH, 'GEMINI_API_KEY')

    with manifest_path.open('a', encoding='utf-8') as manifest:
        for idx, video in enumerate(videos, start=1):
            meta = parse_video_name(video)
            if str(video) in existing and not args.force:
                row = existing[str(video)]
                bucket = row.get('bucket', 'manual_review')
                copy_video(video, args.output_dir / bucket, bucket_names)
                print(f'[{idx}/{len(videos)}] skip existing {meta["pair_id"]} -> {bucket}', flush=True)
                continue
            print(f'[{idx}/{len(videos)}] evaluate {meta["pair_id"]} {meta.get("variant", "")} seed={meta.get("seed", "")}', flush=True)
            started = time.time()
            if args.dry_run:
                if args.rating_mode == 'categorical':
                    result = {
                        'ratings': {k: 'borderline' for k in SCORE_KEYS},
                        'review_confidence': 0.5,
                        'short_rationale': 'Dry run placeholder.',
                        'notable_failure_modes': [],
                    }
                else:
                    result = {
                        'scores': {k: 5 for k in SCORE_KEYS},
                        'review_confidence': 0.5,
                        'short_rationale': 'Dry run placeholder.',
                        'notable_failure_modes': [],
                    }
                usage_metadata = {}
            else:
                source_video, target_video = companion_videos(video)
                if args.rating_mode == 'categorical':
                    prompt_text = CATEGORICAL_EVALUATION_PROMPT
                else:
                    prompt_text = EVALUATION_PROMPT + (TEMPORAL_AUDIT_APPENDIX if args.temporal_audit else '') + (STRICT_FAILURE_FLOORS_APPENDIX if args.strict_failure_floors else '')
                parts = [text_part(prompt_text), text_part(f'Video metadata: {json.dumps(meta)}')]
                add_media_evidence(parts, 'Attached media: source-only MP4 for detailed full-scale inspection.', source_video)
                add_media_evidence(parts, 'Attached media: target-only MP4 for detailed full-scale inspection.', target_video)
                if args.include_side_by_side:
                    add_media_evidence(parts, 'Attached media: side-by-side source-target MP4 for comparison and failure detection.', video)
                evidence_dir = args.output_dir / 'evidence' / video.stem
                if args.include_end_clips:
                    add_media_evidence(parts, f'Attached media: source final {args.end_seconds}s clip. Inspect this for late-video collapse or distortion.', ensure_end_clip(source_video, evidence_dir, args.end_seconds) if source_video else None)
                    add_media_evidence(parts, f'Attached media: target final {args.end_seconds}s clip. Inspect this for late-video collapse or distortion.', ensure_end_clip(target_video, evidence_dir, args.end_seconds) if target_video else None)
                    if args.include_side_by_side:
                        add_media_evidence(parts, f'Attached media: side-by-side final {args.end_seconds}s clip. Inspect this for late-video collapse or distortion.', ensure_end_clip(video, evidence_dir, args.end_seconds))
                if args.include_end_sheets:
                    add_media_evidence(parts, f'Attached image: source final {args.end_seconds}s frame sheet. Inspect every frame for structural failures.', ensure_end_sheet(source_video, evidence_dir, args.end_seconds) if source_video else None)
                    add_media_evidence(parts, f'Attached image: target final {args.end_seconds}s frame sheet. Inspect every frame for structural failures.', ensure_end_sheet(target_video, evidence_dir, args.end_seconds) if target_video else None)
                    if args.include_side_by_side:
                        add_media_evidence(parts, f'Attached image: side-by-side final {args.end_seconds}s frame sheet. Inspect every frame for structural failures.', ensure_end_sheet(video, evidence_dir, args.end_seconds))
                raw_result, usage_metadata = gemini_generate_json(api_key, args.model, parts, args.retries, args.temperature)
                result = validate_categorical_result(raw_result) if args.rating_mode == 'categorical' else validate_numeric_result(raw_result)
            bucket = decide_categorical_bucket(result, args) if args.rating_mode == 'categorical' else decide_numeric_bucket(result, args)
            copied = copy_video(video, args.output_dir / bucket, bucket_names)
            row = {
                'video_path': str(video),
                'copied_path': str(copied),
                'bucket': bucket,
                'metadata': meta,
                'result': result,
                'usage_metadata': usage_metadata,
                'model': args.model,
                'thresholds': {
                    'accept_all_scores_le': args.accept_all_scores_le,
                    'accept_average_score_le': args.accept_average_score_le,
                    'accept_max_score_le': args.accept_max_score_le,
                    'reject_any_score_ge': args.reject_any_score_ge,
                    'manual_confidence_below': args.manual_confidence_below,
                    'categorical_autoreject_count_ge': args.categorical_autoreject_count_ge,
                    'categorical_borderline_autoreject_ge': args.categorical_borderline_autoreject_ge,
                    'categorical_borderline_manual_review_ge': args.categorical_borderline_manual_review_ge,
                    'categorical_low_confidence_autoreject': args.categorical_low_confidence_autoreject,
                },
                'rating_mode': args.rating_mode,
                'evaluation_mode': {
                    'rating_mode': args.rating_mode,
                    'include_side_by_side': args.include_side_by_side,
                    'temporal_audit': args.temporal_audit,
                    'include_end_clips': args.include_end_clips,
                    'include_end_sheets': args.include_end_sheets,
                    'strict_failure_floors': args.strict_failure_floors,
                    'end_seconds': args.end_seconds,
                },
                'elapsed_seconds': round(time.time() - started, 3),
                'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            }
            manifest.write(json.dumps(row) + '\n')
            manifest.flush()
            usage_bits = ''
            if usage_metadata:
                usage_bits = f' input={usage_metadata.get("promptTokenCount", 0)} output={usage_metadata.get("candidatesTokenCount", 0)} total={usage_metadata.get("totalTokenCount", 0)}'
            if args.rating_mode == 'categorical':
                ratings = result['ratings']
                counts = {label: sum(1 for val in ratings.values() if val == label) for label in CATEGORY_VALUES}
                print(f'[{idx}/{len(videos)}] bucket={bucket} auto_reject={counts["auto_reject"]} borderline={counts["borderline"]} acceptable={counts["acceptable"]} conf={result["review_confidence"]:.2f} elapsed={row["elapsed_seconds"]:.1f}s{usage_bits}', flush=True)
            else:
                scores = result['scores']
                avg_score = sum(scores.values()) / len(scores)
                print(f'[{idx}/{len(videos)}] bucket={bucket} max={max(scores.values())} avg={avg_score:.2f} conf={result["review_confidence"]:.2f} elapsed={row["elapsed_seconds"]:.1f}s{usage_bits}', flush=True)

    # Summary from manifest after this run.
    rows=[json.loads(l) for l in manifest_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    counts={b:0 for b in bucket_names}
    for row in rows:
        counts[row.get('bucket','manual_review')] = counts.get(row.get('bucket','manual_review'),0)+1
    print(f'[done] total_rows={len(rows)} buckets={counts} manifest={manifest_path}', flush=True)
    organize_filter_outputs(args.output_dir, manifest_path, args.rating_mode, args.preprocess_manifest, args.keep_evidence)


if __name__ == '__main__':
    main()
