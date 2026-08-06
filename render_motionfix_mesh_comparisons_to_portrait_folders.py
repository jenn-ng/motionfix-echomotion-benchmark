#!/usr/bin/env python3
from __future__ import annotations

import os
import shutil
import subprocess
import time
import sys
from pathlib import Path

ROOT = Path('/home/jn576/SVGVideo')
MOTIONFIX = ROOT / 'MotionFix'
sys.path.insert(0, str(MOTIONFIX))

import joblib
import torch

from src.model.utils.tools import pack_to_render
from src.render.mesh_viz import render_motion
from src.render.video import get_offscreen_renderer

OUT_ROOT = ROOT / 'EchoMotion/outputs/motion_to_video/motionfix_concat_bbox_diverse_10_portrait832x1216'
STACKED_DIR = MOTIONFIX / 'candidate_renders/stacked_comparisons'
TMP_DIR = OUT_ROOT / 'smpl_mesh_tmp'
DATASET = MOTIONFIX / 'data/motionfix-dataset/motionfix.pth.tar'
IDS = ['003400', '004464', '005084', '001826']
FOLDER_BY_ID = {
    '003400': 'concat_003400_raise-both-arms-outstretched-not-bent-fr',
    '004464': 'concat_004464_put-left-hand-behind-body-a-little-more',
    '005084': 'concat_005084_move-both-hands-to-the-side-instead-of-o',
    '001826': 'concat_001826_don-t-step',
}


def slug(text: str) -> str:
    import re
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')[:54]


def render_one(renderer, motion: dict, out_stem: Path) -> Path:
    trans = motion['trans'].detach().cpu().float()
    rots = motion['rots'].detach().cpu().float()
    smpl_params = pack_to_render(trans=trans, rots=rots, pose_repr='aa')
    mp4 = Path(render_motion(renderer, smpl_params, pose_repr='aa', filename=str(out_stem)))
    if not mp4.exists():
        raise FileNotFoundError(mp4)
    return mp4


def stack_horizontal(src: Path, tgt: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'ffmpeg', '-y', '-i', str(src), '-i', str(tgt),
        '-filter_complex', '[0:v]setpts=PTS-STARTPTS[left];[1:v]setpts=PTS-STARTPTS[right];[left][right]hstack=inputs=2[v]',
        '-map', '[v]', '-an', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', str(out)
    ], check=True)


def main() -> None:
    os.chdir(MOTIONFIX)
    os.environ.setdefault('DISPLAY', ':12')
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    STACKED_DIR.mkdir(parents=True, exist_ok=True)

    xvfb = subprocess.Popen(['Xvfb', ':12', '-screen', '1', '960x720x24'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    try:
        data = joblib.load(DATASET)
        renderer = get_offscreen_renderer('./data/body_models')
        for pid in IDS:
            item = data[pid]
            short = slug(item['text'])
            base_name = f'{pid}_{short}_source-target_horizontal_smpl_mesh'
            central = STACKED_DIR / f'{base_name}.mp4'
            dest = OUT_ROOT / FOLDER_BY_ID[pid] / f'{base_name}.mp4'
            if dest.exists() and central.exists():
                print(f'skip {pid}: {dest}')
                continue
            src_mp4 = TMP_DIR / f'{pid}_source_mesh.mp4'
            tgt_mp4 = TMP_DIR / f'{pid}_target_mesh.mp4'
            if not src_mp4.exists():
                render_one(renderer, item['motion_source'], TMP_DIR / f'{pid}_source_mesh')
            if not tgt_mp4.exists():
                render_one(renderer, item['motion_target'], TMP_DIR / f'{pid}_target_mesh')
            stack_horizontal(src_mp4, tgt_mp4, central)
            shutil.copy2(central, dest)
            print(f'{pid}: {dest}')
    finally:
        xvfb.terminate()
        try:
            xvfb.wait(timeout=5)
        except subprocess.TimeoutExpired:
            xvfb.kill()

if __name__ == '__main__':
    main()
