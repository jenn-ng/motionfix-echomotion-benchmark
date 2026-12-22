#!/usr/bin/env python3
"""Preprocess MotionFix pairs for later EchoMotion generation.

This script intentionally stops before EchoMotion video generation.

Per pair it can:
1. Load the MotionFix source/target motion and edit instruction.
2. Send an isolated Gemini API request with source/target SMPL preview media,
   edit instruction, raw SMPL JSON, and optional prior-prompt exclusions to
   produce one detailed prompt.
3. Convert concatenated MotionFix SMPL to EchoMotion-compatible tensor.
4. Apply deterministic bbox/framing preprocessing.
5. Save prompt JSON, prepared tensor paths, and manifest rows.

No previous EchoMotion outputs or previous prompts are read or sent to Gemini unless
explicitly passed as exclusions with --avoid-prompts-from. Yaw/pitch runtime
variants are intentionally left to the later EchoMotion generation stage.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
MOTIONFIX = Path(os.environ.get('MOTIONFIX_DIR', ROOT / 'MotionFix')).resolve()
ENV_PATH = ROOT / '.env'
DATASET = MOTIONFIX / 'data/motionfix-dataset/motionfix.pth.tar'
PY = sys.executable
MOTIONFIX_RENDER_PY = MOTIONFIX / 'mfix-env/bin/python'

DEFAULT_WIDTH = 832
DEFAULT_HEIGHT = 1216
DEFAULT_STEPS = 75


def slugify(text: str, limit: int = 54) -> str:
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')[:limit] or 'motion'


def load_env_key(env_path: Path, key_name: str) -> str:
    if os.environ.get(key_name, '').strip():
        return os.environ[key_name].strip()
    if env_path.exists():
        for raw_line in env_path.read_text(encoding='utf-8').splitlines():
            line = raw_line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            if key.strip() == key_name:
                value = value.strip().strip('"').strip("'")
                if value:
                    return value
    raise SystemExit(f'Missing {key_name}. Add it to {env_path} or the process environment.')


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def to_np(x: Any) -> np.ndarray:
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def pose_array(motion: dict[str, Any], trim_end: int = 0, pad_last: int = 0, pad_first: int = 0) -> np.ndarray:
    trans = to_np(motion['trans']).astype(np.float32)
    rots = to_np(motion['rots']).astype(np.float32)
    arr = np.concatenate([trans, rots], axis=1)
    if trim_end:
        arr = arr[:-trim_end]
    if pad_first:
        arr = np.concatenate([np.repeat(arr[:1], pad_first, axis=0), arr], axis=0)
    if pad_last:
        arr = np.concatenate([arr, np.repeat(arr[-1:], pad_last, axis=0)], axis=0)
    return arr


def frame_plan(fs: int, ft: int, source_start_dup: int = 8, target_start_dup: int = 8) -> dict[str, int]:
    """Plan concat frames using disposable start buffers only.

    EchoMotion requires generated frames T = 4n + 1. The raw pose array has one
    more row than T after conversion, so raw_frames must be 2 mod 4.
    """
    if source_start_dup < 0 or target_start_dup < 0:
        raise ValueError('source_start_dup and target_start_dup must be nonnegative')
    total = fs + source_start_dup + target_start_dup + ft
    extra_total = (2 - total) % 4
    source_extra = (extra_total + 1) // 2
    target_extra = extra_total // 2
    source_buffer = source_start_dup + source_extra
    target_buffer = target_start_dup + target_extra
    raw_needed = total + extra_total
    frames = raw_needed - 1
    if (frames - 1) % 4 != 0:
        raise ValueError(f'Internal frame plan error: frames={frames} is not 4n+1')
    trim_src = trim_tgt = 0
    pad_src = pad_tgt = 0
    return {
        'frames': frames,
        'raw_frames': raw_needed,
        'source_trim_end': trim_src,
        'target_trim_end': trim_tgt,
        'source_pad_last': pad_src,
        'target_pad_last': pad_tgt,
        'source_start_dup': source_start_dup,
        'target_start_dup': target_start_dup,
        'source_extra_start_dup': source_extra,
        'target_extra_start_dup': target_extra,
        'source_start_buffer': source_buffer,
        'target_start_buffer': target_buffer,
        'modulo_extra_start_dup': extra_total,
        'source_visible_start_frame': source_buffer,
        'source_visible_end_frame': source_buffer + fs,
        'target_visible_start_frame': source_buffer + fs + target_buffer,
        'target_visible_end_frame': source_buffer + fs + target_buffer + max(ft - 1, 0),
        'source_visible_frames': fs,
        'target_visible_frames': max(ft - 1, 0),
        'split_frame': fs,
    }


def media_part(path: Path) -> dict[str, Any]:
    mime = mimetypes.guess_type(str(path))[0]
    if not mime:
        mime = 'video/mp4' if path.suffix.lower() == '.mp4' else 'image/jpeg'
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    return {'inline_data': {'mime_type': mime, 'data': data}}


def text_part(text: str) -> dict[str, str]:
    return {'text': text}


def find_preview(preview_dirs: list[Path], pair_id: str, role: str) -> Path | None:
    patterns = [
        f'{pair_id}_{role}_*_smpl_mesh.mp4',
        f'{pair_id}_{role}_*.mp4',
        f'{pair_id}_{role}-*.mp4',
        f'{pair_id}*{role}*.mp4',
        f'{pair_id}_{role}_*.jpg',
        f'{pair_id}*{role}*.jpg',
        f'{pair_id}_{role}_*.png',
        f'{pair_id}*{role}*.png',
    ]
    for preview_dir in preview_dirs:
        for pattern in patterns:
            hits = sorted(preview_dir.glob(pattern))
            if hits:
                return hits[0]
    return None


def ensure_pair_previews(args: argparse.Namespace, pair_id: str, generated_preview_dir: Path) -> tuple[Path | None, Path | None]:
    preview_dirs = [generated_preview_dir, args.preview_dir]
    src = find_preview(preview_dirs, pair_id, 'source')
    tgt = find_preview(preview_dirs, pair_id, 'target')
    if src and tgt:
        return src, tgt
    if not args.render_missing_previews:
        return src, tgt
    renderer_py = args.renderer_python
    if not renderer_py.exists():
        raise SystemExit(f'MotionFix renderer python not found: {renderer_py}')
    generated_preview_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([
        renderer_py,
        ROOT / 'render_motionfix_pair_previews.py',
        '--dataset', args.dataset,
        '--ids', pair_id,
        '--output-dir', generated_preview_dir,
        '--body-model-dir', args.body_model_dir,
    ], ROOT, args.dry_run)
    return find_preview(preview_dirs, pair_id, 'source'), find_preview(preview_dirs, pair_id, 'target')


def optional_raw_pose_json(item: dict[str, Any], max_frames: int | None) -> dict[str, Any]:
    def one(motion: dict[str, Any]) -> list[list[float]]:
        arr = pose_array(motion)
        if max_frames is not None and len(arr) > max_frames:
            idx = np.linspace(0, len(arr) - 1, max_frames, dtype=int)
            arr = arr[idx]
        return [[round(float(v), 6) for v in row] for row in arr]
    return {
        'format': 'Each frame is 69 floats: 3 root translation values followed by 22 axis-angle joint rotations flattened as 22*3 values. This raw JSON is included for direct inspection alongside the source/target preview media.',
        'source_pose': one(item['motion_source']),
        'target_pose': one(item['motion_target']),
    }


def build_gemini_instruction(
    pair_id: str,
    edit_instruction: str,
    include_raw: dict[str, Any],
    avoid_context: dict[str, Any] | None = None,
) -> str:
    payload = {
        'task': 'Generate one detailed photorealistic text prompt for a human motion-conditioned video model.',
        'strict_context_rule': 'Use only the information in this request. Do not rely on prior examples, prior generated videos, remembered prompts, previous actor/background choices, or any context outside this request.',
        'pair_id': pair_id,
        'motionfix_edit_instruction': edit_instruction,
        'inputs_attached': [
            'source SMPL preview media',
            'target SMPL preview media',
            'raw SMPL motion data converted into JSON text',
            'short MotionFix edit instruction connecting the source and target',
        ],
        'your_job': [
            'Infer the broad human action category from the source and target motion observations, as well as the short edit instruction bridging them.',
            'Choose a realistic adult actor identity, setting, and clothing style that naturally fit the broad action.',
            'Write one detailed text prompt for generating a single concatenated source-then-target video with the same actor, outfit, lighting, and background throughout.',
            'The prompt should describe the broad action naturally, but should not over-specify exact source-target differences in a way that fights the supplied motion.',
        ],
        'selection_requirements': [
            'Choose a realistic adult actor identity independently for this motion pair, including a clearly stated race or ethnicity.',
            'Choose the setting independently for this motion pair.',
            'Choose the clothing independently for this motion pair.',
            'Do not reuse or infer choices from prior outputs, prior prompts, or anything outside the current request.',
            'Do not default to any single setting type, room color, clothing silhouette, clothing color, or shoe type. Make each prompt variant visually distinct in actor identity, setting, clothing category, clothing colors, and background composition.',
            'Activewear is allowed when it fits the motion and the per-motion quota allows it. Do not globally avoid activewear, but do not force it when another clothing style better fits the motion, actor, and setting.',
            'Use a broad range of motion-readable clothing categories across a batch. Avoid repeatedly returning to the same clothing formality, silhouette, layering style, fabric type, or outfit structure unless the motion specifically calls for it.',
            'Use a broad range of clothing colors across a batch. Avoid repeatedly returning to the same dominant color palette or high-contrast/low-contrast color relationship unless the specific prompt constraints require it.',
            'Prefer noticeably varied real-world settings and wardrobe types across a batch. Settings may be indoor or outdoor, private or public, quiet or visually rich, as long as the motion remains readable and the subject has enough open space.',
            'Prefer a setting that naturally supports the observed motion without forcing a specific context, but avoid making most scenes visually sparse, generic, undecorated, or dependent on only one vague lighting cue.',
            'Each setting should include concrete visible environmental detail. Unless the space is inherently decorated, include at least one stationary furniture item, architectural feature, fixture, or background object with specified material/color/placement.',
            'Prefer clothing that matches the setting and keeps the motion readable.',
            'Avoid clothing or accessories that obscure limb movement or introduce unstable visual details.',
            'The setting should provide enough open space for the full movement and should not introduce distracting background activity.',
            'Avoid handheld objects.',
            'Avoid other people, moving background objects, readable text, mirrors, and reflective surfaces.',
        ],
        'final_prompt_format': {
            'paragraph_count': 3,
            'separator': 'blank line between paragraphs',
            'total_words': 'about 300-350 words',
            'paragraph_1': 'about 130-160 words; actor age range, race/ethnicity, skin tone, build, hair, expression, gaze, facial appearance, body proportions, clothing color, fit, fabric, shoes, empty hands/no handheld objects, posture, broad motion/action, natural body tension and physically plausible movement',
            'paragraph_2': 'about 110-140 words; physical setting, floor, walls, background elements, lighting, shadows, at least one visible stationary furniture item/architectural feature/fixture/background object unless the setting is inherently decorated, specific placement/material/color of major background elements, stable readable environment, no other people, no moving objects, no readable text, no mirrors, no reflective surfaces',
            'paragraph_3': 'about 60-80 words; fixed full-body camera, level waist-height viewpoint, straight-on front view, full body visible from head to toe, clear space above the head, shoes visible with space below, enough side room for arm movement, photorealistic cinematic style, stable identity, stable lighting, natural proportions, realistic fabric folds',
        },
        'forbidden_in_final_prompt': ['MotionFix', 'EchoMotion', 'SMPL', 'source', 'target', 'edit instruction', 'conditioning', 'bounding boxes', 'motion tensors', 'numeric motion data'],
        'return_json_only': {
            'motion_category': 'short phrase',
            'setting_family': 'one broad family label invented by you, such as home, workplace, outdoor, public_interior, education, creative_space, transit_space, fitness_studio, performance_space, or other',
            'clothing_family': 'one broad family label invented by you, such as casual, smart_casual, workwear, loungewear, outdoor_casual, activewear, formal_but_motion_readable, costume_like_but_motion_readable, or other',
            'is_fitness_setting': 'boolean',
            'is_activewear': 'boolean',
            'selected_setting': 'short phrase describing the chosen setting',
            'selected_clothing': 'short phrase describing the chosen clothing',
            'selected_actor_identity': 'short phrase describing the chosen actor identity',
            'actor_appearance_family': 'compact label summarizing age range, race/ethnicity, gender presentation, build, and hair category for diversity checking',
            'dominant_top_color': 'single broad color word for the main upper-body clothing',
            'dominant_bottom_color': 'single broad color word for the main lower-body clothing',
            'background_complexity': 'simple, moderate, or rich',
            'stationary_background_items': 'short list of visible stationary furniture, fixtures, architectural features, or background objects included in the setting',
            'prompt': 'the final three-paragraph prompt string',
        },
        'raw_motion_data': include_raw,
    }
    if avoid_context:
        payload['avoid_previous_prompt_choices'] = avoid_context
        payload['selection_requirements'].append('Avoid the prior actor identities, setting families, specific settings, clothing families, specific clothing, and visual prompt patterns listed in avoid_previous_prompt_choices. Similar synonyms or lightly reworded versions still count as reuse.')
    return json.dumps(payload, indent=2)



def semantic_bucket(text: Any, kind: str) -> str:
    t = str(text or '').lower()
    if kind == 'setting':
        groups = [
            ('home', ['home', 'living room', 'apartment', 'bedroom', 'kitchen', 'loft', 'house', 'residential']),
            ('creative_space', ['studio', 'artist', 'creative', 'workshop', 'maker', 'gallery', 'rehearsal', 'practice room']),
            ('fitness_studio', ['gym', 'fitness', 'training', 'dojo', 'martial', 'dance studio', 'therapy studio', 'exercise']),
            ('workplace', ['office', 'conference', 'warehouse', 'clinic', 'shop floor', 'laboratory', 'workspace']),
            ('education', ['classroom', 'library', 'campus', 'school', 'lecture']),
            ('public_interior', ['museum', 'community center', 'lobby', 'atrium', 'station concourse', 'hall']),
            ('outdoor_urban', ['sidewalk', 'plaza', 'courtyard', 'rooftop', 'alley', 'street', 'parking lot']),
            ('outdoor_natural', ['park', 'garden', 'trail', 'field', 'beach', 'lawn']),
            ('performance_space', ['stage', 'theater', 'auditorium', 'black box']),
            ('transit_space', ['platform', 'bus stop', 'station', 'terminal']),
        ]
    else:
        groups = [
            ('activewear', ['activewear', 'athletic', 'joggers', 'leggings', 'track pants', 'training sneakers', 'workout', 'sportswear', 'sweatshirt']),
            ('loungewear', ['loungewear', 'knit trousers', 'sweatpants', 'pajama', 'soft pants', 'hoodie']),
            ('casual', ['casual', 'jeans', 'denim', 't-shirt', 'tee', 'sneakers', 'canvas shoes']),
            ('smart_casual', ['button', 'blouse', 'chinos', 'loafers', 'cardigan', 'polo']),
            ('workwear', ['uniform', 'workwear', 'apron', 'scrubs', 'coveralls', 'boots']),
            ('outdoor_casual', ['jacket', 'windbreaker', 'cargo', 'hiking', 'trail shoes']),
            ('formal_motion_readable', ['dress shirt', 'slacks', 'skirt', 'dress', 'suit']),
        ]
    for name, terms in groups:
        if any(term in t for term in terms):
            return name
    return normalize_family(text)


def collect_prior_prompt_exclusions(paths: list[Path], pair_ids: set[str] | None = None, max_prompts: int = 80) -> dict[str, Any] | None:
    actors: list[str] = []
    settings: list[str] = []
    clothing: list[str] = []
    setting_families: set[str] = set()
    clothing_families: set[str] = set()
    prompt_snippets: list[str] = []
    seen = 0
    for base in paths:
        candidates = []
        if base.is_file():
            candidates = [base]
        elif (base / 'manifest.jsonl').exists():
            candidates = [base / 'manifest.jsonl']
        elif base.exists():
            candidates = sorted((base / 'prompts').glob('*_prompt.json'))
        for path in candidates:
            if path.name == 'manifest.jsonl':
                for line in path.read_text(encoding='utf-8').splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if pair_ids and str(rec.get('pair_id')) not in pair_ids:
                        continue
                    result = rec.get('prompt_result') or {}
                    _collect_one_prior(result, actors, settings, clothing, setting_families, clothing_families, prompt_snippets)
                    seen += 1
                    if seen >= max_prompts:
                        break
            else:
                result = json.loads(path.read_text(encoding='utf-8'))
                if pair_ids:
                    m = re.match(r'(\d{6})_', path.name)
                    if not m or m.group(1) not in pair_ids:
                        continue
                _collect_one_prior(result, actors, settings, clothing, setting_families, clothing_families, prompt_snippets)
                seen += 1
            if seen >= max_prompts:
                break
    if not seen:
        return None
    return {
        'instruction': 'These are prior prompt choices from earlier runs. They are supplied only as exclusions. Do not imitate their actor, clothing, setting, or overall visual pattern.',
        'prior_actor_identities': sorted(set(actors))[:max_prompts],
        'prior_specific_settings': sorted(set(settings))[:max_prompts],
        'prior_specific_clothing': sorted(set(clothing))[:max_prompts],
        'prior_setting_families': sorted(setting_families),
        'prior_clothing_families': sorted(clothing_families),
        'prior_prompt_snippets': prompt_snippets[:20],
    }


def _collect_one_prior(result: dict[str, Any], actors: list[str], settings: list[str], clothing: list[str], setting_families: set[str], clothing_families: set[str], prompt_snippets: list[str]) -> None:
    actor = str(result.get('selected_actor_identity') or '').strip()
    setting = str(result.get('selected_setting') or '').strip()
    cloth = str(result.get('selected_clothing') or '').strip()
    prompt = str(result.get('prompt') or '').strip()
    if actor:
        actors.append(actor)
    if setting:
        settings.append(setting)
    if cloth:
        clothing.append(cloth)
    setting_families.add(semantic_bucket(' '.join([setting, str(result.get('setting_family') or ''), prompt[:900]]), 'setting'))
    clothing_families.add(semantic_bucket(' '.join([cloth, str(result.get('clothing_family') or ''), prompt[:900]]), 'clothing'))
    if prompt:
        prompt_snippets.append(prompt[:700])


def parse_iteration_counts(values: list[str] | None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values or []:
        if ':' not in value:
            raise SystemExit(f'Invalid --iteration-counts entry {value!r}; expected ID:N')
        pair_id, raw_count = value.split(':', 1)
        pair_id = pair_id.strip()
        try:
            count = int(raw_count)
        except ValueError as exc:
            raise SystemExit(f'Invalid iteration count in {value!r}') from exc
        if count < 1:
            raise SystemExit(f'Iteration count must be >= 1 in {value!r}')
        counts[pair_id] = count
    return counts


def semantic_actor_bucket(text: Any) -> str:
    t = str(text or '').lower()
    gender = 'unspecified_gender'
    for name, terms in [
        ('woman', ['woman', 'female']),
        ('man', ['man', 'male']),
        ('nonbinary', ['nonbinary', 'non-binary', 'androgynous']),
    ]:
        if any(term in t for term in terms):
            gender = name
            break
    ethnicity = 'unspecified_ethnicity'
    for name, terms in [
        ('east_asian', ['east asian', 'chinese', 'japanese', 'korean']),
        ('south_asian', ['south asian', 'indian', 'pakistani', 'bangladeshi', 'sri lankan']),
        ('black', ['black', 'african', 'afro']),
        ('latino', ['latino', 'latina', 'hispanic']),
        ('middle_eastern', ['middle eastern', 'middle-eastern', 'arab', 'persian']),
        ('white', ['white', 'caucasian', 'fair skin']),
        ('southeast_asian', ['southeast asian', 'filipino', 'vietnamese', 'thai', 'indonesian']),
        ('indigenous', ['indigenous', 'native american', 'first nations']),
    ]:
        if any(term in t for term in terms):
            ethnicity = name
            break
    build = 'unspecified_build'
    for name, terms in [
        ('slender', ['slender', 'slim', 'lean']),
        ('average', ['average', 'balanced', 'medium']),
        ('sturdy', ['sturdy', 'stocky', 'broad', 'robust']),
        ('curvy', ['curvy', 'soft build', 'fuller']),
        ('athletic', ['athletic', 'fit', 'muscular']),
    ]:
        if any(term in t for term in terms):
            build = name
            break
    hair = 'unspecified_hair'
    for name, terms in [
        ('short_dark', ['short dark', 'short black', 'cropped dark']),
        ('short_light', ['short blonde', 'short light', 'short gray', 'short grey']),
        ('long_dark', ['long dark', 'long black', 'dark hair tied', 'black hair tied']),
        ('curly', ['curly', 'curls', 'coiled']),
        ('wavy', ['wavy']),
        ('covered_or_bald', ['bald', 'shaved', 'headscarf', 'hijab']),
    ]:
        if any(term in t for term in terms):
            hair = name
            break
    return '_'.join([gender, ethnicity, build, hair])


def visual_pattern_fields(result: dict[str, Any]) -> dict[str, str]:
    prompt = str(result.get('prompt') or '')
    actor_text = ' '.join(str(result.get(k, '')) for k in ['actor_appearance_family', 'selected_actor_identity', 'prompt'])
    return {
        'actor_family': normalize_family(result.get('actor_appearance_family')) if result.get('actor_appearance_family') else semantic_actor_bucket(actor_text),
        'top_color': normalize_family(result.get('dominant_top_color') or ''),
        'bottom_color': normalize_family(result.get('dominant_bottom_color') or ''),
        'background_complexity': normalize_family(result.get('background_complexity') or ''),
    }



def load_existing_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(manifest_path.read_text(encoding='utf-8').splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f'Invalid JSON in existing manifest {manifest_path}:{line_no}: {exc}') from exc
    return rows


def existing_completed_iterations(rows: list[dict[str, Any]]) -> dict[str, set[int]]:
    completed: dict[str, set[int]] = {}
    for row in rows:
        pair_id = str(row.get('pair_id') or '')
        iteration = row.get('iteration')
        if not pair_id or not isinstance(iteration, int):
            continue
        if row.get('prompt_result') or row.get('prompt_json_path'):
            completed.setdefault(pair_id, set()).add(iteration)
    return completed


def rebuild_resume_states(rows: list[dict[str, Any]], quota_counts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    pair_states: dict[str, dict[str, Any]] = {}
    for row in rows:
        result = row.get('prompt_result')
        pair_id = str(row.get('pair_id') or '')
        if not pair_id or not isinstance(result, dict):
            continue
        fields = row.get('quota_fields') if isinstance(row.get('quota_fields'), dict) else None
        if fields is None:
            fields = classify_quota_fields(result)
        update_quota_counts(fields, quota_counts)
        state = pair_states.setdefault(pair_id, new_pair_diversity_state())
        update_pair_diversity_state(result, fields, state)
    return pair_states

def quota_limit(percent: float, total: int) -> int:
    if percent <= 0:
        return 0
    return max(1, math.floor((percent / 100.0) * total))


def pair_activewear_limit(args: argparse.Namespace, total_iterations: int) -> int:
    if args.max_pair_activewear_pct is not None and args.max_pair_activewear_pct >= 0:
        return quota_limit(args.max_pair_activewear_pct, total_iterations)
    return args.max_pair_activewear_appearances


def normalize_family(value: Any) -> str:
    text = str(value or 'unspecified').strip().lower()
    text = re.sub(r'[^a-z0-9]+', '_', text).strip('_')
    return text or 'unspecified'


def classify_quota_fields(result: dict[str, Any]) -> dict[str, Any]:
    setting_text = ' '.join(str(result.get(k, '')) for k in ['setting_family', 'selected_setting', 'prompt'])
    clothing_text = ' '.join(str(result.get(k, '')) for k in ['clothing_family', 'selected_clothing', 'prompt'])
    setting_family = semantic_bucket(setting_text, 'setting')
    clothing_family = semantic_bucket(clothing_text, 'clothing')
    is_fitness = bool(result.get('is_fitness_setting'))
    is_activewear = bool(result.get('is_activewear'))
    text = ' '.join(str(result.get(k, '')) for k in ['selected_setting', 'selected_clothing', 'prompt']).lower()
    if any(term in text for term in ['gym', 'fitness', 'training room', 'martial arts', 'dojo', 'dance studio', 'rehearsal room', 'physical therapy', 'athletic studio', 'exercise room']):
        is_fitness = True
    if any(term in text for term in ['activewear', 'athletic', 'joggers', 'leggings', 'track pants', 'training sneakers', 'workout', 'fitted athletic', 'sportswear']):
        is_activewear = True
    return {
        'setting_family': setting_family,
        'clothing_family': clothing_family,
        'is_fitness_setting': is_fitness,
        'is_activewear': is_activewear,
    }


def quota_snapshot(counts: dict[str, Any], limits: dict[str, int]) -> dict[str, Any]:
    return {
        'limits': limits,
        'used_fitness_settings': counts['fitness_settings'],
        'used_activewear': counts['activewear'],
        'used_setting_families': counts['setting_families'],
        'used_clothing_families': counts['clothing_families'],
    }


def quota_violations(fields: dict[str, Any], counts: dict[str, Any], limits: dict[str, int]) -> list[str]:
    violations: list[str] = []
    if fields['is_fitness_setting'] and counts['fitness_settings'] >= limits['fitness_settings']:
        violations.append('fitness_setting_quota_exceeded')
    if fields['is_activewear'] and counts['activewear'] >= limits['activewear']:
        violations.append('activewear_quota_exceeded')
    sf = fields['setting_family']
    cf = fields['clothing_family']
    if counts['setting_families'].get(sf, 0) >= limits['same_setting_family']:
        violations.append(f'setting_family_quota_exceeded:{sf}')
    if counts['clothing_families'].get(cf, 0) >= limits['same_clothing_family']:
        violations.append(f'clothing_family_quota_exceeded:{cf}')
    return violations


def update_quota_counts(fields: dict[str, Any], counts: dict[str, Any]) -> None:
    if fields['is_fitness_setting']:
        counts['fitness_settings'] += 1
    if fields['is_activewear']:
        counts['activewear'] += 1
    sf = fields['setting_family']
    cf = fields['clothing_family']
    counts['setting_families'][sf] = counts['setting_families'].get(sf, 0) + 1
    counts['clothing_families'][cf] = counts['clothing_families'].get(cf, 0) + 1


def new_pair_diversity_state() -> dict[str, Any]:
    return {
        'fitness_settings': 0,
        'activewear': 0,
        'setting_keys': set(),
        'actor_keys': set(),
        'clothing_keys': set(),
        'actor_family_keys': set(),
        'top_colors': set(),
        'bottom_colors': set(),
    }


def iteration_diversity_violations(result: dict[str, Any], fields: dict[str, Any], state: dict[str, Any], args: argparse.Namespace, iteration: int, total_iterations: int) -> list[str]:
    violations: list[str] = []
    setting_key = fields.get('setting_family') or semantic_bucket(result.get('selected_setting'), 'setting')
    visual = visual_pattern_fields(result)
    actor_key = visual['actor_family']
    clothing_key = fields.get('clothing_family') or semantic_bucket(result.get('selected_clothing'), 'clothing')
    if args.distinct_iteration_settings and setting_key in state['setting_keys']:
        violations.append(f'repeated_setting:{setting_key}')
    if args.distinct_iteration_actors and actor_key in state['actor_keys']:
        violations.append(f'repeated_actor:{actor_key}')
    if args.distinct_iteration_clothing and clothing_key in state['clothing_keys']:
        violations.append(f'repeated_clothing:{clothing_key}')
    if actor_key in state['actor_family_keys']:
        violations.append(f'repeated_actor_appearance_family:{actor_key}')
    if visual['top_color'] and visual['top_color'] in state['top_colors']:
        violations.append(f'repeated_top_color:{visual["top_color"]}')
    if visual['bottom_color'] and visual['bottom_color'] in state['bottom_colors']:
        violations.append(f'repeated_bottom_color:{visual["bottom_color"]}')
    if fields['is_fitness_setting'] and state['fitness_settings'] >= args.max_pair_fitness_appearances:
        violations.append('pair_fitness_setting_quota_exceeded')
    max_pair_activewear = pair_activewear_limit(args, total_iterations)
    if fields['is_activewear'] and state['activewear'] >= max_pair_activewear:
        violations.append('pair_activewear_quota_exceeded')
    activewear_after = state['activewear'] + (1 if fields['is_activewear'] else 0)
    remaining_after = total_iterations - iteration
    if activewear_after + remaining_after < args.min_pair_activewear_appearances:
        violations.append('pair_activewear_minimum_would_be_missed')
    return violations


def update_pair_diversity_state(result: dict[str, Any], fields: dict[str, Any], state: dict[str, Any]) -> None:
    if fields['is_fitness_setting']:
        state['fitness_settings'] += 1
    if fields['is_activewear']:
        state['activewear'] += 1
    state['setting_keys'].add(fields.get('setting_family') or semantic_bucket(result.get('selected_setting'), 'setting'))
    visual = visual_pattern_fields(result)
    state['actor_keys'].add(normalize_family(result.get('selected_actor_identity')))
    state['actor_family_keys'].add(visual['actor_family'])
    if visual['top_color']:
        state['top_colors'].add(visual['top_color'])
    if visual['bottom_color']:
        state['bottom_colors'].add(visual['bottom_color'])
    state['clothing_keys'].add(fields.get('clothing_family') or semantic_bucket(result.get('selected_clothing'), 'clothing'))


def serializable_pair_diversity_state(state: dict[str, Any]) -> dict[str, Any]:
    return {
        'fitness_settings': state['fitness_settings'],
        'activewear': state['activewear'],
        'setting_keys': sorted(state['setting_keys']),
        'actor_keys': sorted(state['actor_keys']),
        'clothing_keys': sorted(state['clothing_keys']),
        'actor_family_keys': sorted(state['actor_family_keys']),
        'top_colors': sorted(state['top_colors']),
        'bottom_colors': sorted(state['bottom_colors']),
    }


def iteration_retry_instruction(violations: list[str], state: dict[str, Any], args: argparse.Namespace, iteration: int, total_iterations: int) -> str:
    return json.dumps({
        'iteration_retry_required': True,
        'iteration': iteration,
        'total_iterations_for_this_motion_pair': total_iterations,
        'violations_to_fix': violations,
        'already_used_for_this_motion_pair': serializable_pair_diversity_state(state),
        'limits_for_this_motion_pair': {
            'max_fitness_or_studio_appearances': args.max_pair_fitness_appearances,
            'min_activewear_appearances': args.min_pair_activewear_appearances,
            'max_activewear_appearances': pair_activewear_limit(args, total_iterations),
            'max_activewear_pct': args.max_pair_activewear_pct,
            'distinct_settings_required': args.distinct_iteration_settings,
            'distinct_actor_identities_required': args.distinct_iteration_actors,
            'distinct_clothing_required': args.distinct_iteration_clothing,
        },
        'instruction': 'Revise the JSON response for this same motion pair and iteration. Choose a visibly different actor appearance family, setting family, setting details, clothing family, clothing silhouette, and dominant clothing colors from prior iterations for this motion pair. Activewear is allowed until the maximum is reached, but it should not be forced unless the run explicitly sets a nonzero minimum activewear requirement. Preserve motion readability and the required three-paragraph prompt format.',
    }, indent=2)


def quota_retry_instruction(violations: list[str], snapshot: dict[str, Any]) -> str:
    return json.dumps({
        'quota_retry_required': True,
        'violations_to_fix': violations,
        'batch_quota_state': snapshot,
        'instruction': 'Revise the JSON response for this same motion pair. Choose a different setting family, clothing family, and/or non-activewear outfit as needed to satisfy the quota violations. Preserve motion readability and the same three-paragraph prompt format.',
    }, indent=2)


class GeminiRequestError(RuntimeError):
    pass


def normalize_gemini_json(value: Any, pair_id: str, iter_label: str) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        print(f'[{pair_id} {iter_label}] Gemini returned a single-item JSON array; unwrapping it.', flush=True)
        return value[0]
    raise SystemExit(f'Gemini JSON for {pair_id} {iter_label} was not an object or single-object list: {value}')


def gemini_generate_json(api_key: str, model: str, parts: list[dict[str, Any]], retries: int, temperature: float, service_tier: str | None, timeout: int) -> dict[str, Any]:
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}'
    payload = {
        'contents': [{'role': 'user', 'parts': parts}],
        'generationConfig': {
            'temperature': temperature,
            'responseMimeType': 'application/json',
        },
    }
    if service_tier:
        payload['service_tier'] = service_tier
    data = json.dumps(payload).encode('utf-8')
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode('utf-8'))
            texts: list[str] = []
            for candidate in body.get('candidates', []):
                for part in candidate.get('content', {}).get('parts', []):
                    if 'text' in part:
                        texts.append(str(part['text']))
            if not texts:
                raise GeminiRequestError(f'Gemini returned no text: {json.dumps(body)[:1000]}')
            return json.loads('\n'.join(texts))
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode('utf-8', errors='replace')[:1200]
            last_error = GeminiRequestError(f'HTTP {exc.code} {exc.reason}: {msg}')
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= retries:
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, GeminiRequestError) as exc:
            last_error = exc
            if attempt >= retries:
                break
        wait = min(60, 4 * (attempt + 1))
        print(f'[gemini:{model}] retrying in {wait}s after error: {last_error}')
        time.sleep(wait)
    raise SystemExit(f'Gemini request failed for {model}: {last_error}')


def run_cmd(cmd: list[Any], cwd: Path, dry_run: bool) -> None:
    print('+', ' '.join(str(x) for x in cmd))
    if not dry_run:
        subprocess.run([str(x) for x in cmd], cwd=str(cwd), check=True)


def prepare_motion_tensor(args: argparse.Namespace, item: dict[str, Any], pair_id: str, out_dir: Path) -> dict[str, Any]:
    edit = item['text']
    short = slugify(edit, 40)
    plan = frame_plan(len(item['motion_source']['trans']), len(item['motion_target']['trans']), args.source_start_dup, args.target_start_dup)
    raw_dir = out_dir / 'raw_concat'
    motion_dir = out_dir / 'motions'
    raw_dir.mkdir(parents=True, exist_ok=True)
    motion_dir.mkdir(parents=True, exist_ok=True)
    stem = f'concat_{pair_id}_{short}'

    src = pose_array(item['motion_source'], plan['source_trim_end'], plan['source_pad_last'], plan['source_start_buffer'])
    tgt = pose_array(item['motion_target'], plan['target_trim_end'], plan['target_pad_last'], plan['target_start_buffer'])
    raw = np.concatenate([src, tgt], axis=0)
    raw_path = raw_dir / f'{stem}_source-target_raw{plan["raw_frames"]}.npy'
    if not args.dry_run:
        np.save(raw_path, {'pose': raw})

    base = motion_dir / f'{stem}_source-target_canonlocal.pt'
    bbox = motion_dir / f'{stem}_source-target_bbox.pt'
    current = bbox

    if not base.exists() or args.force:
        run_cmd([PY, 'convert_motionfix_to_echomotion.py', raw_path, '--smplh-root', args.body_model_dir, '--output-dir', motion_dir, '--canonicalize-dart', '--include-local', '--local-from-canonical', '--name-suffix', '_canonlocal'], ROOT, args.dry_run)
        produced = motion_dir / f'{raw_path.stem}_canonlocal.pt'
        if not args.dry_run and produced.exists() and produced != base:
            produced.replace(base)

    if not bbox.exists() or args.force:
        cmd = [PY, 'scale_echomotion_motion_bbox.py', base, bbox]
        if args.center_xy:
            cmd.append('--center-xy')
        cmd.extend([
            '--target-span-x', args.target_span_x,
            '--target-span-y', args.target_span_y,
            '--target-span-z', args.target_span_z,
            '--margin', args.bbox_margin,
            '--min-scale', args.min_scale,
            '--max-scale', args.max_scale,
        ])
        run_cmd(cmd, ROOT, args.dry_run)

    return {
        'stem': stem,
        'raw_concat': str(raw_path),
        'canonlocal_tensor': str(base),
        'bbox_tensor': str(bbox),
        'final_prepared_tensor': str(current),
        'frames': plan['frames'],
        'raw_frames': plan['raw_frames'],
        'split_frame': plan['split_frame'],
        'source_visible_start_frame': plan['source_visible_start_frame'],
        'source_visible_end_frame': plan['source_visible_end_frame'],
        'target_visible_start_frame': plan['target_visible_start_frame'],
        'target_visible_end_frame': plan['target_visible_end_frame'],
        'source_visible_frames': plan['source_visible_frames'],
        'target_visible_frames': plan['target_visible_frames'],
        'source_start_dup': plan['source_start_dup'],
        'target_start_dup': plan['target_start_dup'],
        'source_extra_start_dup': plan['source_extra_start_dup'],
        'target_extra_start_dup': plan['target_extra_start_dup'],
        'source_start_buffer': plan['source_start_buffer'],
        'target_start_buffer': plan['target_start_buffer'],
        'modulo_extra_start_dup': plan['modulo_extra_start_dup'],
        'width': args.width,
        'height': args.height,
        'steps': args.steps,
        'motion_format': 'canonlocal + local features',
        'yaw_degrees': 0,
        'pitch_degrees': 0,
        'roll_degrees': 0,
        'orientation_note': 'No yaw/pitch/roll tensor rotation is applied in preprocessing; leave body orientation variants to the later EchoMotion generation stage.',
        'bbox': {
            'target_span_x': args.target_span_x,
            'target_span_y': args.target_span_y,
            'target_span_z': args.target_span_z,
            'margin': args.bbox_margin,
            'min_scale': args.min_scale,
            'max_scale': args.max_scale,
            'center_xy': args.center_xy,
        },
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Preprocess MotionFix pairs into Gemini prompts and EchoMotion-ready tensors. Does not run EchoMotion video generation.')
    ap.add_argument('--body-model-dir', type=Path, default=MOTIONFIX / 'data/body_models')
    ap.add_argument('--dataset', type=Path, default=DATASET)
    ap.add_argument('--split-file', type=Path, default=MOTIONFIX / 'data/motionfix-dataset/splits.json', help='MotionFix split JSON used when --split is set.')
    ap.add_argument('--split', choices=['train', 'val', 'test', 'all'], default='all', help='Dataset split to select from. Use --split test for the held-out MotionFix test set.')
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'work/prepared')
    ap.add_argument('--ids', nargs='*', help='Explicit MotionFix pair ids to process.')
    ap.add_argument('--num-pairs', type=int, default=1, help='Number of pairs to process when --ids is omitted, or cap when --ids is provided.')
    ap.add_argument('--iterations-per-pair', type=int, default=1, help='Number of independent Gemini prompt variants to generate for each selected MotionFix pair.')
    ap.add_argument('--iteration-counts', nargs='*', help='Optional per-ID prompt counts, formatted as ID:N. Overrides --iterations-per-pair for those IDs.')
    ap.add_argument('--enforce-iteration-diversity', action='store_true', help="Retry Gemini prompts so each pair's iterations use different actor/background choices and respect per-pair activewear/fitness limits.")
    ap.add_argument('--max-pair-fitness-appearances', type=int, default=1, help='Max fitness/studio settings allowed across iterations for one MotionFix pair when --enforce-iteration-diversity is enabled.')
    ap.add_argument('--min-pair-activewear-appearances', type=int, default=0, help='Min activewear/gymwear outfits required across iterations for one MotionFix pair when --enforce-iteration-diversity is enabled.')
    ap.add_argument('--max-pair-activewear-appearances', type=int, default=1, help='Legacy fixed max activewear/gymwear outfits allowed across iterations for one MotionFix pair. Used only when --max-pair-activewear-pct is negative.')
    ap.add_argument('--max-pair-activewear-pct', type=float, default=20.0, help='Max percent of prompt iterations for one MotionFix pair allowed to use activewear/gymwear when --enforce-iteration-diversity is enabled. Default 20.')
    ap.add_argument('--distinct-iteration-settings', action='store_true', default=True, help='Require different selected_setting across iterations when --enforce-iteration-diversity is enabled. Default true.')
    ap.add_argument('--allow-repeat-iteration-settings', dest='distinct_iteration_settings', action='store_false')
    ap.add_argument('--distinct-iteration-actors', action='store_true', default=True, help='Require different selected_actor_identity across iterations when --enforce-iteration-diversity is enabled. Default true.')
    ap.add_argument('--allow-repeat-iteration-actors', dest='distinct_iteration_actors', action='store_false')
    ap.add_argument('--distinct-iteration-clothing', action='store_true', default=False, help='Also require different selected_clothing across iterations when --enforce-iteration-diversity is enabled.')
    ap.add_argument('--start-index', type=int, default=0, help='Dataset-order start index when --ids is omitted.')
    ap.add_argument('--random', action='store_true', help='Randomly select --num-pairs ids from the dataset when --ids is omitted.')
    ap.add_argument('--fill-random', action='store_true', help='If --ids provides fewer than --num-pairs, randomly select the remaining pair ids from the dataset.')
    ap.add_argument('--selection-seed', type=int, default=20260724, help='Random seed used by --fill-random.')
    ap.add_argument('--preview-dir', type=Path, default=MOTIONFIX / 'candidate_renders', help='Folder containing existing source/target SMPL preview MP4/JPG/PNG files.')
    ap.add_argument('--generated-preview-dir', type=Path, default=None, help='Where to render missing source/target SMPL preview MP4s. Default: OUTPUT_DIR/smpl_previews.')
    ap.add_argument('--render-missing-previews', action='store_true', default=True, help='Render missing source/target SMPL previews before Gemini. Default true.')
    ap.add_argument('--no-render-missing-previews', dest='render_missing_previews', action='store_false')
    ap.add_argument('--renderer-python', type=Path, default=MOTIONFIX_RENDER_PY, help='Python executable for MotionFix/aitviewer rendering.')
    ap.add_argument('--require-previews', action='store_true', default=True, help='Require source and target preview media for Gemini. Default true.')
    ap.add_argument('--allow-missing-previews', dest='require_previews', action='store_false', help='Allow Gemini calls without preview media; not recommended.')
    ap.add_argument('--raw-smpl-max-frames', type=int, default=None, help='Raw 69-D SMPL JSON is always included; optionally sample this many frames per source/target. Default: include all frames.')
    ap.add_argument('--gemini-model', default='gemini-3.5-flash-lite')
    ap.add_argument('--gemini-retries', type=int, default=8)
    ap.add_argument('--gemini-temperature', type=float, default=0.7)
    ap.add_argument('--gemini-service-tier', default=None, choices=['standard', 'flex', 'priority'], help='Optional Gemini service tier. Use flex for lower-cost synchronous requests.')
    ap.add_argument('--gemini-timeout', type=int, default=900, help='Per-request Gemini timeout in seconds. Flex can queue, so this should be longer than standard.')
    ap.add_argument('--avoid-prompts-from', nargs='*', type=Path, default=[], help='Prior run dirs, manifest.jsonl files, or prompt dirs whose choices should be sent to Gemini as exclusions.')
    ap.add_argument('--max-prior-prompts', type=int, default=80, help='Maximum prior prompts to summarize as exclusions from --avoid-prompts-from.')
    ap.add_argument('--enforce-diversity-quotas', action='store_true', help='Enable batch-level diversity quota checks and Gemini retries. Default off.')
    ap.add_argument('--max-fitness-setting-pct', type=float, default=15.0, help='Max percent of batch allowed to use fitness/studio/training settings.')
    ap.add_argument('--max-activewear-pct', type=float, default=20.0, help='Max percent of batch allowed to use activewear/gymwear.')
    ap.add_argument('--max-same-setting-family-pct', type=float, default=15.0, help='Max percent of batch allowed for one setting family.')
    ap.add_argument('--max-same-clothing-family-pct', type=float, default=15.0, help='Max percent of batch allowed for one clothing family.')
    ap.add_argument('--quota-retries', type=int, default=3, help='Retries for Gemini prompt generation when quota metadata violates batch diversity limits.')
    ap.add_argument('--iteration-repeat-retry-threshold', type=int, default=4, help='Retry for per-motion repeated visual categories only when at least this many soft repeat categories are repeated. Hard per-pair caps still retry immediately.')
    ap.add_argument('--prepare-motion', action='store_true', default=True, help='Convert MotionFix pair to EchoMotion-ready tensor and apply bbox/framing preprocessing. Default true.')
    ap.add_argument('--skip-motion-prep', dest='prepare_motion', action='store_false')
    ap.add_argument('--width', type=int, default=DEFAULT_WIDTH)
    ap.add_argument('--height', type=int, default=DEFAULT_HEIGHT)
    ap.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    ap.add_argument('--source-start-dup', type=int, default=8, help='Minimum duplicate source frame-0 rows prepended before the visible source motion.')
    ap.add_argument('--target-start-dup', type=int, default=8, help='Minimum duplicate target frame-0 rows inserted before the visible target motion.')
    ap.add_argument('--target-span-x', type=float, default=0.70)
    ap.add_argument('--target-span-y', type=float, default=9.00)
    ap.add_argument('--target-span-z', type=float, default=0.55)
    ap.add_argument('--bbox-margin', type=float, default=0.90)
    ap.add_argument('--min-scale', type=float, default=0.30)
    ap.add_argument('--max-scale', type=float, default=0.38)
    ap.add_argument('--center-xy', action='store_true', default=True)
    ap.add_argument('--no-center-xy', dest='center_xy', action='store_false')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='Plan and validate without API calls or tensor writes.')
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    for key in ('dataset', 'output_dir', 'renderer_python', 'body_model_dir', 'generated_preview_dir'):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir = args.output_dir / 'prompts'
    payload_dir = args.output_dir / 'gemini_payloads'
    prompt_dir.mkdir(parents=True, exist_ok=True)
    payload_dir.mkdir(parents=True, exist_ok=True)
    generated_preview_dir = args.generated_preview_dir or (args.output_dir / 'smpl_previews')

    data = joblib.load(args.dataset)
    dataset_ids = list(data.keys())
    if args.split != 'all':
        splits = load_json(args.split_file)
        if args.split not in splits:
            raise SystemExit(f'--split {args.split!r} not found in {args.split_file}. Available: {sorted(splits)}')
        split_ids = [str(pair_id) for pair_id in splits[args.split]]
        missing = [pair_id for pair_id in split_ids if pair_id not in data]
        if missing:
            raise SystemExit(f'{len(missing)} id(s) from split {args.split!r} are missing from dataset. First missing: {missing[:10]}')
        dataset_ids = split_ids
    rng = random.Random(args.selection_seed)
    if args.ids:
        ids = list(dict.fromkeys(args.ids))
        if len(ids) < args.num_pairs:
            if not args.fill_random:
                raise SystemExit(f'--ids supplied {len(ids)} id(s), but --num-pairs={args.num_pairs}. Add --fill-random to randomly select the remaining {args.num_pairs - len(ids)}.')
            pool = [pair_id for pair_id in dataset_ids if pair_id not in ids]
            needed = args.num_pairs - len(ids)
            if needed > len(pool):
                raise SystemExit(f'Cannot fill {needed} random ids; only {len(pool)} ids available after exclusions.')
            ids.extend(rng.sample(pool, needed))
        else:
            ids = ids[: args.num_pairs]
    elif args.random:
        if args.num_pairs > len(dataset_ids):
            raise SystemExit(f'--num-pairs={args.num_pairs} exceeds dataset size {len(dataset_ids)}.')
        ids = rng.sample(dataset_ids, args.num_pairs)
    else:
        ids = dataset_ids[args.start_index: args.start_index + args.num_pairs]

    iteration_counts = parse_iteration_counts(args.iteration_counts)
    unknown_counts = sorted(set(iteration_counts) - set(ids))
    if unknown_counts:
        raise SystemExit(f'--iteration-counts includes id(s) not selected by --ids/--random: {unknown_counts}')
    def count_for(pair_id: str) -> int:
        return iteration_counts.get(pair_id, args.iterations_per_pair)
    total_variants = sum(count_for(pair_id) for pair_id in ids)
    avoid_context = collect_prior_prompt_exclusions(args.avoid_prompts_from, set(ids), args.max_prior_prompts) if args.avoid_prompts_from else None

    api_key = None if args.dry_run else load_env_key(ENV_PATH, 'GEMINI_API_KEY')
    manifest_path = args.output_dir / 'manifest.jsonl'
    print(f'Output: {args.output_dir}')
    print(f'Pairs: {len(ids)}')
    print(f'Split: {args.split} ({args.split_file})')
    print(f'Default iterations per pair: {args.iterations_per_pair}')
    print(f'Per-ID iteration counts: {iteration_counts or {}}')
    print(f'Total prompt variants: {total_variants}')
    print('Selected IDs: ' + ' '.join(ids))
    print(f'Gemini model: {args.gemini_model}')
    print(f'Motion prep: {args.prepare_motion}')
    print(f'Render missing previews: {args.render_missing_previews}')
    if avoid_context:
        print(f'Prior prompt exclusions loaded: {len(avoid_context.get("prior_prompt_snippets", []))} snippets, {len(avoid_context.get("prior_specific_settings", []))} settings, {len(avoid_context.get("prior_specific_clothing", []))} clothing choices')
    limits = {
        'fitness_settings': quota_limit(args.max_fitness_setting_pct, total_variants),
        'activewear': quota_limit(args.max_activewear_pct, total_variants),
        'same_setting_family': quota_limit(args.max_same_setting_family_pct, total_variants),
        'same_clothing_family': quota_limit(args.max_same_clothing_family_pct, total_variants),
    }
    quota_counts = {
        'fitness_settings': 0,
        'activewear': 0,
        'setting_families': {},
        'clothing_families': {},
    }
    existing_rows = load_existing_manifest(manifest_path)
    completed_iterations = existing_completed_iterations(existing_rows)
    resume_pair_states = rebuild_resume_states(existing_rows, quota_counts)
    if existing_rows:
        done_rows = sum(len(v) for v in completed_iterations.values())
        print(f'Resume manifest: {len(existing_rows)} row(s), {done_rows} completed prompt iteration(s); completed work will be skipped.')
    print(f'Enforce diversity quotas: {args.enforce_diversity_quotas}')
    print(f'Enforce per-pair iteration diversity: {args.enforce_iteration_diversity}')
    print(f'Quota limits: {limits}')

    with manifest_path.open('a', encoding='utf-8') as manifest:
        total_pairs = len(ids)
        for pair_index, pair_id in enumerate(ids, start=1):
            print(f'[{pair_index}/{total_pairs}] {pair_id}: start')
            if pair_id not in data:
                raise SystemExit(f'Pair id not found: {pair_id}')
            item = data[pair_id]
            edit = str(item['text'])
            short = slugify(edit)
            source_preview, target_preview = ensure_pair_previews(args, pair_id, generated_preview_dir)
            if args.require_previews and (source_preview is None or target_preview is None):
                raise SystemExit(f'Missing preview media for {pair_id}. source={source_preview} target={target_preview}. Use --allow-missing-previews only for testing.')

            raw_json = optional_raw_pose_json(item, args.raw_smpl_max_frames)
            base_instruction = build_gemini_instruction(pair_id, edit, raw_json, avoid_context)

            parts_base = [text_part(base_instruction)]
            if source_preview:
                parts_base.append(text_part('Attached media: source SMPL preview for this pair.'))
                parts_base.append(media_part(source_preview))
            if target_preview:
                parts_base.append(text_part('Attached media: target SMPL preview for this pair.'))
                parts_base.append(media_part(target_preview))

            motion_info = prepare_motion_tensor(args, item, pair_id, args.output_dir) if args.prepare_motion else None
            pair_diversity_state = resume_pair_states.get(pair_id, new_pair_diversity_state())

            pair_iterations = count_for(pair_id)
            done_for_pair = completed_iterations.get(pair_id, set())
            for iteration in range(1, pair_iterations + 1):
                iter_label = f'v{iteration:02d}'
                if iteration in done_for_pair:
                    print(f'[{pair_index}/{total_pairs}] {pair_id} {iter_label}/{pair_iterations}: skip existing')
                    continue
                print(f'[{pair_index}/{total_pairs}] {pair_id} {iter_label}/{pair_iterations}: prompt start')
                iteration_instruction = json.dumps({
                    'iteration_request': True,
                    'iteration': iteration,
                    'total_iterations_for_this_motion_pair': pair_iterations,
                    'instruction': 'Generate a visually distinct prompt variant for this same motion pair. The broad motion should remain compatible with the same source-target SMPL motion, but actor identity and background setting should differ from the other iterations for this pair.',
                    'already_used_for_this_motion_pair': serializable_pair_diversity_state(pair_diversity_state),
                }, indent=2)
                payload_path = payload_dir / f'{pair_id}_{iter_label}_{short}_gemini_instruction.json'
                payload_path.write_text(base_instruction + '\n\n' + iteration_instruction, encoding='utf-8')
                parts = list(parts_base) + [text_part(iteration_instruction)]

                prompt_result = None
                quota_fields = None
                quota_violation_list: list[str] = []
                iteration_violation_list: list[str] = []
                if not args.dry_run:
                    attempt_parts = list(parts)
                    for quota_attempt in range(args.quota_retries + 1):
                        service_tier = None if args.gemini_service_tier in {None, 'standard'} else args.gemini_service_tier
                        prompt_result = gemini_generate_json(api_key, args.gemini_model, attempt_parts, args.gemini_retries, args.gemini_temperature, service_tier, args.gemini_timeout)
                        prompt_result = normalize_gemini_json(prompt_result, pair_id, iter_label)
                        if 'prompt' not in prompt_result:
                            raise SystemExit(f'Gemini JSON for {pair_id} {iter_label} did not contain prompt: {prompt_result}')
                        quota_fields = classify_quota_fields(prompt_result)
                        prompt_result.update(quota_fields)
                        quota_violation_list = quota_violations(quota_fields, quota_counts, limits) if args.enforce_diversity_quotas else []
                        iteration_violation_list = iteration_diversity_violations(prompt_result, quota_fields, pair_diversity_state, args, iteration, pair_iterations) if args.enforce_iteration_diversity else []
                        soft_iteration_repeats = [v for v in iteration_violation_list if v.startswith('repeated_')]
                        hard_iteration_violations = [v for v in iteration_violation_list if not v.startswith('repeated_')]
                        active_iteration_violations = hard_iteration_violations
                        if len(soft_iteration_repeats) >= args.iteration_repeat_retry_threshold:
                            active_iteration_violations += soft_iteration_repeats
                        all_violations = quota_violation_list + active_iteration_violations
                        if not all_violations:
                            break
                        if quota_attempt >= args.quota_retries:
                            print(f'[{pair_index}/{total_pairs}] {pair_id} {iter_label}: violations remain after retries: {all_violations}; accepting last response')
                            break
                        print(f'[{pair_index}/{total_pairs}] {pair_id} {iter_label}: retry {quota_attempt + 1}/{args.quota_retries} for {all_violations}')
                        retry_parts = list(parts)
                        if quota_violation_list:
                            retry_parts.append(text_part(quota_retry_instruction(quota_violation_list, quota_snapshot(quota_counts, limits))))
                        if active_iteration_violations:
                            retry_parts.append(text_part(iteration_retry_instruction(active_iteration_violations, pair_diversity_state, args, iteration, pair_iterations)))
                        attempt_parts = retry_parts
                    if quota_fields is not None:
                        update_quota_counts(quota_fields, quota_counts)
                        update_pair_diversity_state(prompt_result, quota_fields, pair_diversity_state)
                    (prompt_dir / f'{pair_id}_{iter_label}_{short}_prompt.json').write_text(json.dumps(prompt_result, indent=2), encoding='utf-8')

                record = {
                    'pair_id': pair_id,
                    'iteration': iteration,
                    'iterations_per_pair': pair_iterations,
                    'edit_instruction': edit,
                    'source_preview': str(source_preview) if source_preview else None,
                    'target_preview': str(target_preview) if target_preview else None,
                    'gemini_instruction_path': str(payload_path),
                    'prompt_json_path': str(prompt_dir / f'{pair_id}_{iter_label}_{short}_prompt.json') if prompt_result else None,
                    'prompt_result': prompt_result,
                    'quota_fields': quota_fields,
                    'quota_violations': quota_violation_list,
                    'iteration_diversity_violations': iteration_violation_list,
                    'quota_snapshot_after': quota_snapshot(quota_counts, limits),
                    'pair_diversity_snapshot_after': serializable_pair_diversity_state(pair_diversity_state),
                    'motion_info': motion_info,
                    'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                }
                manifest.write(json.dumps(record) + '\n')
                manifest.flush()
                print(f'[{pair_index}/{total_pairs}] {pair_id} {iter_label}: prompt={bool(prompt_result)} motion_prep={bool(motion_info)}')


if __name__ == '__main__':
    main()
