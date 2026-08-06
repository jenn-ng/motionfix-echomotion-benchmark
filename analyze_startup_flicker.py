#!/usr/bin/env python3
import argparse
import csv
import json
import statistics
from pathlib import Path

import cv2
import numpy as np


def frame_luma(frame):
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    return float(yuv[:, :, 0].mean())


def frame_rgb_mean(frame):
    return frame.reshape(-1, 3).mean(axis=0).astype(float)


def read_metrics(path, max_frames, baseline_start, baseline_end):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {path}")

    lumas = []
    rgbs = []
    idx = 0
    while idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        lumas.append(frame_luma(frame))
        rgbs.append(frame_rgb_mean(frame))
        idx += 1
    cap.release()

    if len(lumas) <= baseline_start:
        raise RuntimeError(f"too few frames in {path}: {len(lumas)}")

    baseline_slice = slice(baseline_start, min(baseline_end, len(lumas)))
    baseline_luma = float(np.median(np.array(lumas)[baseline_slice]))
    baseline_rgb = np.median(np.stack(rgbs)[baseline_slice], axis=0)

    luma_delta = np.array(lumas) - baseline_luma
    rgb_dist = np.linalg.norm(np.stack(rgbs) - baseline_rgb, axis=1)
    return {
        "num_read_frames": len(lumas),
        "baseline_luma": baseline_luma,
        "luma": lumas,
        "luma_delta": luma_delta.tolist(),
        "rgb_dist": rgb_dist.tolist(),
    }


def count_startup_anomaly(metrics, check_frames, luma_threshold, rgb_threshold, settle_required):
    flags = []
    for i in range(min(check_frames, metrics["num_read_frames"])):
        flags.append(
            abs(metrics["luma_delta"][i]) >= luma_threshold
            or metrics["rgb_dist"][i] >= rgb_threshold
        )

    last_bad = -1
    for i, bad in enumerate(flags):
        if bad:
            last_bad = i
        elif last_bad >= 0:
            future = flags[i : min(len(flags), i + settle_required)]
            if not any(future):
                break
    return last_bad + 1, flags


def quantiles(values):
    if not values:
        return {}
    ordered = sorted(values)
    def pct(p):
        pos = (len(ordered) - 1) * p
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        if lo == hi:
            return ordered[lo]
        return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)

    return {
        "min": ordered[0],
        "p25": pct(0.25),
        "median": pct(0.50),
        "p75": pct(0.75),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "max": ordered[-1],
        "mean": statistics.fmean(values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--glob", default="**/*source-target.mp4")
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=64)
    parser.add_argument("--baseline-start", type=int, default=16)
    parser.add_argument("--baseline-end", type=int, default=48)
    parser.add_argument("--check-frames", type=int, default=24)
    parser.add_argument("--luma-threshold", type=float, default=8.0)
    parser.add_argument("--rgb-threshold", type=float, default=12.0)
    parser.add_argument("--settle-required", type=int, default=4)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(input_dir.glob(args.glob))
    if args.max_videos > 0:
        paths = paths[: args.max_videos]

    rows = []
    errors = []
    for path in paths:
        try:
            metrics = read_metrics(path, args.max_frames, args.baseline_start, args.baseline_end)
            flicker_frames, flags = count_startup_anomaly(
                metrics,
                args.check_frames,
                args.luma_threshold,
                args.rgb_threshold,
                args.settle_required,
            )
            rows.append({
                "path": str(path),
                "flicker_frames": flicker_frames,
                "frame0_luma_delta": metrics["luma_delta"][0],
                "max_abs_luma_delta_first12": float(np.max(np.abs(metrics["luma_delta"][:12]))),
                "max_rgb_dist_first12": float(np.max(metrics["rgb_dist"][:12])),
                "baseline_luma": metrics["baseline_luma"],
                "flags_first24": "".join("1" if x else "0" for x in flags),
            })
        except Exception as exc:
            errors.append({"path": str(path), "error": str(exc)})

    with (output_dir / "startup_flicker_analysis.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["path", "error"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "input_dir": str(input_dir),
        "videos_found": len(paths),
        "videos_analyzed": len(rows),
        "errors": errors,
        "settings": vars(args),
        "flicker_frames": quantiles([r["flicker_frames"] for r in rows]),
        "frame0_luma_delta": quantiles([r["frame0_luma_delta"] for r in rows]),
        "max_abs_luma_delta_first12": quantiles([r["max_abs_luma_delta_first12"] for r in rows]),
        "max_rgb_dist_first12": quantiles([r["max_rgb_dist_first12"] for r in rows]),
        "count_over_8_frames": sum(r["flicker_frames"] > 8 for r in rows),
        "count_over_12_frames": sum(r["flicker_frames"] > 12 for r in rows),
        "worst": sorted(rows, key=lambda r: r["flicker_frames"], reverse=True)[:10],
    }
    with (output_dir / "startup_flicker_analysis_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
