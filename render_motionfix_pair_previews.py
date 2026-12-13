#!/usr/bin/env python3
"""Render source/target SMPL mesh preview MP4s for arbitrary MotionFix pair ids."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent
MOTIONFIX = Path(os.environ.get('MOTIONFIX_DIR', ROOT / 'MotionFix')).resolve()
sys.path.insert(0, str(MOTIONFIX))

from src.model.utils.tools import pack_to_render
from src.render.mesh_viz import render_motion
from src.render.video import get_offscreen_renderer

DATASET = MOTIONFIX / 'data/motionfix-dataset/motionfix.pth.tar'


def slugify(text: str, limit: int = 54) -> str:
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')[:limit] or 'motion'


def render_one(renderer, motion: dict, out_stem: Path) -> Path:
    trans = motion['trans'].detach().cpu().float()
    rots = motion['rots'].detach().cpu().float()
    smpl_params = pack_to_render(trans=trans, rots=rots, pose_repr='aa')
    mp4 = Path(render_motion(renderer, smpl_params, pose_repr='aa', filename=str(out_stem)))
    if not mp4.exists():
        raise FileNotFoundError(mp4)
    return mp4


def stack_vertical(src: Path, tgt: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'ffmpeg', '-y', '-i', str(src), '-i', str(tgt),
        '-filter_complex', '[0:v]setpts=PTS-STARTPTS[top];[1:v]setpts=PTS-STARTPTS[bottom];[top][bottom]vstack=inputs=2[v]',
        '-map', '[v]', '-an', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', str(out),
    ], check=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Render MotionFix source/target SMPL mesh preview MP4s.')
    ap.add_argument('--dataset', type=Path, default=DATASET)
    ap.add_argument('--ids', nargs='+', required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--display', default=':12')
    ap.add_argument('--body-model-dir', type=Path, default=MOTIONFIX / 'data/body_models')
    ap.add_argument('--stacked', action='store_true', help='Also create a source-target vertical comparison MP4.')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = joblib.load(args.dataset)
    os.chdir(MOTIONFIX)
    os.environ.setdefault('DISPLAY', args.display)

    xvfb = None
    if not os.environ.get('DISPLAY_ALREADY_RUNNING'):
        xvfb = subprocess.Popen(['Xvfb', args.display, '-screen', '1', '960x720x24'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
    try:
        renderer = None if args.dry_run else get_offscreen_renderer(str(args.body_model_dir))
        for pair_id in args.ids:
            if pair_id not in data:
                raise SystemExit(f'Pair id not found: {pair_id}')
            item = data[pair_id]
            short = slugify(str(item['text']))
            src_out = args.output_dir / f'{pair_id}_source_{short}_smpl_mesh.mp4'
            tgt_out = args.output_dir / f'{pair_id}_target_{short}_smpl_mesh.mp4'
            stack_out = args.output_dir / f'{pair_id}_{short}_source-target_vertical_smpl_mesh.mp4'
            print(pair_id, src_out, tgt_out)
            if args.dry_run:
                continue
            if args.force or not src_out.exists():
                produced = render_one(renderer, item['motion_source'], src_out.with_suffix(''))
                if produced != src_out and produced.exists():
                    produced.replace(src_out)
            if args.force or not tgt_out.exists():
                produced = render_one(renderer, item['motion_target'], tgt_out.with_suffix(''))
                if produced != tgt_out and produced.exists():
                    produced.replace(tgt_out)
            if args.stacked and (args.force or not stack_out.exists()):
                stack_vertical(src_out, tgt_out, stack_out)
    finally:
        if xvfb is not None:
            xvfb.terminate()
            try:
                xvfb.wait(timeout=5)
            except subprocess.TimeoutExpired:
                xvfb.kill()


if __name__ == '__main__':
    main()
