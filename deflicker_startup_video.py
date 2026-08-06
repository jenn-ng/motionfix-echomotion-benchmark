#!/usr/bin/env python3
"""Reduce startup exposure flicker in EchoMotion MP4s.

This is a conservative postprocess: it estimates a stable luma baseline from later
startup frames, then only scales the first few frames toward that baseline when
those frames are brighter than expected. It preserves frame count and timing.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def frame_luma(frame: np.ndarray) -> float:
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)[:, :, 0].mean())


def read_video(path: Path) -> tuple[list[np.ndarray], float, tuple[int, int]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f'Could not open video: {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f'No frames read from video: {path}')
    return frames, fps, (width, height)


def write_video_cv2(path: Path, frames: list[np.ndarray], fps: float, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        raise SystemExit(f'Could not write video: {path}')
    for frame in frames:
        writer.write(frame)
    writer.release()


def reencode_h264(tmp_path: Path, output: Path, crf: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
        '-i', str(tmp_path), '-c:v', 'libx264', '-crf', str(crf),
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output),
    ], check=True)


def correct_frames(
    frames: list[np.ndarray],
    correction_frames: int,
    baseline_start: int,
    baseline_end: int,
    threshold: float,
    strength: float,
) -> tuple[list[np.ndarray], dict[str, object]]:
    lumas = [frame_luma(f) for f in frames[: max(baseline_end, correction_frames, 1)]]
    if len(lumas) <= baseline_start:
        baseline_start = max(0, len(lumas) // 3)
    baseline_end = min(len(lumas), max(baseline_start + 1, baseline_end))
    baseline = float(np.median(lumas[baseline_start:baseline_end]))

    fixed: list[np.ndarray] = []
    applied = []
    for i, frame in enumerate(frames):
        if i < correction_frames:
            y = frame_luma(frame)
            excess = max(0.0, y - baseline - threshold)
            ramp = max(0.0, 1.0 - i / max(1, correction_frames))
            target = y - excess * ramp * strength
            scale = target / max(y, 1e-6)
            if scale < 0.999:
                frame = np.clip(frame.astype(np.float32) * scale, 0, 255).astype(np.uint8)
            applied.append({'frame': i, 'luma_before': round(y, 4), 'scale': round(float(scale), 6)})
        fixed.append(frame)

    fixed_lumas = [frame_luma(f) for f in fixed[: len(lumas)]]
    report = {
        'baseline_luma': round(baseline, 4),
        'baseline_window': [baseline_start, baseline_end],
        'correction_frames': correction_frames,
        'threshold': threshold,
        'strength': strength,
        'max_first8_delta_before': round(max(lumas[:8]) - baseline, 4) if len(lumas) >= 8 else None,
        'max_first8_delta_after': round(max(fixed_lumas[:8]) - baseline, 4) if len(fixed_lumas) >= 8 else None,
        'applied': applied,
    }
    return fixed, report


def main() -> None:
    ap = argparse.ArgumentParser(description='Conservatively reduce EchoMotion startup exposure flicker.')
    ap.add_argument('input', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--correction-frames', type=int, default=12)
    ap.add_argument('--baseline-start', type=int, default=16)
    ap.add_argument('--baseline-end', type=int, default=48)
    ap.add_argument('--threshold', type=float, default=2.0)
    ap.add_argument('--strength', type=float, default=1.0)
    ap.add_argument('--crf', type=int, default=18)
    ap.add_argument('--report', type=Path, default=None)
    args = ap.parse_args()

    frames, fps, size = read_video(args.input)
    fixed, report = correct_frames(
        frames,
        correction_frames=args.correction_frames,
        baseline_start=args.baseline_start,
        baseline_end=args.baseline_end,
        threshold=args.threshold,
        strength=args.strength,
    )

    with tempfile.TemporaryDirectory(prefix='deflicker_startup_') as td:
        tmp_path = Path(td) / 'tmp.mp4'
        write_video_cv2(tmp_path, fixed, fps, size)
        reencode_h264(tmp_path, args.output, args.crf)

    report.update({'input': str(args.input), 'output': str(args.output), 'fps': fps, 'size': list(size), 'frames': len(frames)})
    report_path = args.report or args.output.with_suffix('.deflicker_report.json')
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
