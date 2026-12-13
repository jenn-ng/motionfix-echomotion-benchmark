#!/usr/bin/env python3
"""Rebuild conditioning tensors and the generation manifest from saved prompts."""
import argparse
import json
from itertools import groupby
from pathlib import Path

import joblib

from prepare_motionfix_echomotion_preprocess import DATASET, MOTIONFIX, prepare_motion_tensor


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, default=root / 'recipes/motionve-5129.jsonl')
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--body-model-dir', type=Path, default=MOTIONFIX / 'data/body_models')
    parser.add_argument('--output-dir', type=Path, default=root / 'work/prepared')
    parser.add_argument('--ids', nargs='+', help='Replay only these MotionFix IDs.')
    parser.add_argument('--limit', type=int, help='Maximum prompt variants to replay.')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    args.body_model_dir = args.body_model_dir.resolve()
    out = args.output_dir.resolve()
    rows = [json.loads(line) for line in args.recipe.read_text().splitlines() if line.strip()]
    if args.ids:
        missing = set(args.ids) - {row['pair_id'] for row in rows}
        if missing:
            parser.error(f'IDs missing from recipe: {sorted(missing)}')
        rows = [row for row in rows if row['pair_id'] in args.ids]
    if args.limit is not None:
        if args.limit < 1:
            parser.error('--limit must be positive')
        rows = rows[:args.limit]
    data = joblib.load(args.dataset)
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / 'manifest.jsonl.tmp'
    with temporary.open('w', encoding='utf-8') as manifest:
        for pair_id, variants in groupby(rows, key=lambda row: row['pair_id']):
            if pair_id not in data:
                raise ValueError(f'MotionFix dataset is missing {pair_id}')
            item = data[pair_id]
            for variant in variants:
                render = variant['render']
                if item['text'] != variant['edit_instruction']:
                    raise ValueError(f'MotionFix instruction differs for {pair_id}')
                options = argparse.Namespace(
                    body_model_dir=args.body_model_dir, dry_run=False, force=args.force,
                    source_start_dup=8, target_start_dup=8, center_xy=True,
                    target_span_x=0.70, target_span_y=9.00, target_span_z=0.55,
                    bbox_margin=0.90, min_scale=0.30, max_scale=0.38,
                    width=render['width'], height=render['height'], steps=render['steps'],
                )
                motion = prepare_motion_tensor(options, item, pair_id, out)
                if any(motion[key] != value for key, value in render.items()):
                    raise ValueError(f'Replayed motion settings differ for {pair_id}')
                manifest.write(json.dumps({
                    'pair_id': pair_id,
                    'iteration': variant['iteration'],
                    'edit_instruction': variant['edit_instruction'],
                    'prompt_result': {'prompt': variant['prompt']},
                    'generation_seeds': variant['generation_seeds'],
                    'motion_info': motion,
                }, ensure_ascii=False) + '\n')
    temporary.replace(out / 'manifest.jsonl')


if __name__ == '__main__':
    main()
