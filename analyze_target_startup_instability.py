#!/usr/bin/env python3
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np


def read_frames(path, n):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def gray_small(frame, size=(96, 144)):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def luma(frame):
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)[:, :, 0].mean())


def metrics_for(path, n_frames, baseline_start, baseline_end, check_frames):
    frames = read_frames(path, n_frames)
    if len(frames) <= baseline_start:
        raise RuntimeError(f"too few frames: {len(frames)}")

    grays = [gray_small(f) for f in frames]
    lumas = np.array([luma(f) for f in frames], dtype=np.float32)
    base_frames = grays[baseline_start:min(baseline_end, len(grays))]
    base = np.median(np.stack(base_frames), axis=0)
    base_luma = float(np.median(lumas[baseline_start:min(baseline_end, len(lumas))]))

    mse_to_base = np.array([float(np.mean((g - base) ** 2)) for g in grays], dtype=np.float32)
    mad_to_base = np.array([float(np.mean(np.abs(g - base))) for g in grays], dtype=np.float32)
    luma_delta = lumas - base_luma
    inter_mad = np.array(
        [0.0] + [float(np.mean(np.abs(grays[i] - grays[i - 1]))) for i in range(1, len(grays))],
        dtype=np.float32,
    )

    # Count how many target-start frames look different from the settled target.
    # This is intentionally broader than luma flicker: it catches pose/shape/scene instability.
    stable_mad = float(np.median(mad_to_base[baseline_start:min(baseline_end, len(mad_to_base))]))
    stable_inter = float(np.median(inter_mad[max(1, baseline_start):min(baseline_end, len(inter_mad))]))
    mad_threshold = max(8.0, stable_mad + 8.0)
    inter_threshold = max(7.5, stable_inter + 7.5)

    flags = []
    for i in range(min(check_frames, len(frames))):
        flags.append(bool(mad_to_base[i] >= mad_threshold or inter_mad[i] >= inter_threshold))

    startup_frames = 0
    last_bad = -1
    for i, bad in enumerate(flags):
        if bad:
            last_bad = i
        elif last_bad >= 0 and not any(flags[i:i + 3]):
            break
    startup_frames = last_bad + 1

    return {
        "num_read_frames": len(frames),
        "startup_frames": int(startup_frames),
        "frame0_luma_delta": float(luma_delta[0]),
        "frame0_mad_to_base": float(mad_to_base[0]),
        "frame1_inter_mad": float(inter_mad[1]) if len(inter_mad) > 1 else 0.0,
        "max_mad_first8": float(np.max(mad_to_base[:min(8, len(mad_to_base))])),
        "max_inter_mad_first8": float(np.max(inter_mad[:min(8, len(inter_mad))])),
        "flags_first16": "".join("1" if x else "0" for x in flags[:16]),
    }


def make_contact_sheet(paths, out_path, frames_per_video=12, thumb_w=112, thumb_h=164):
    rows = []
    label_h = 28
    for idx, path in enumerate(paths):
        frames = read_frames(path, frames_per_video)
        thumbs = []
        for j in range(frames_per_video):
            if j < len(frames):
                thumb = cv2.resize(frames[j], (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
            else:
                thumb = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
            cv2.putText(thumb, f"f{j}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
            cv2.putText(thumb, f"f{j}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            thumbs.append(thumb)
        strip = np.concatenate(thumbs, axis=1)
        label = np.full((label_h, strip.shape[1], 3), 245, dtype=np.uint8)
        rel = "/".join(path.parts[-5:])
        text = f"{idx + 1:02d} {rel}"[:150]
        cv2.putText(label, text, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        rows.append(np.concatenate([label, strip], axis=0))
    sheet = np.concatenate(rows, axis=0)
    cv2.imwrite(str(out_path), sheet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--sample-size", type=int, default=25)
    ap.add_argument("--selection-seed", type=int, default=20260729)
    ap.add_argument("--include", action="append", default=[])
    ap.add_argument("--n-frames", type=int, default=40)
    ap.add_argument("--baseline-start", type=int, default=12)
    ap.add_argument("--baseline-end", type=int, default=32)
    ap.add_argument("--check-frames", type=int, default=16)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(args.input_dir).glob("**/*_target.mp4"))
    rng = random.Random(args.selection_seed)
    sample = rng.sample(paths, min(args.sample_size, len(paths)))
    for inc in args.include:
        p = Path(inc)
        if p.exists() and p not in sample:
            sample.insert(0, p)

    rows = []
    errors = []
    for path in paths:
        try:
            row = metrics_for(path, args.n_frames, args.baseline_start, args.baseline_end, args.check_frames)
            row["path"] = str(path)
            row["sampled_for_contact_sheet"] = str(path in sample)
            rows.append(row)
        except Exception as exc:
            errors.append({"path": str(path), "error": str(exc)})

    fieldnames = ["path", "sampled_for_contact_sheet", "startup_frames", "frame0_luma_delta",
                  "frame0_mad_to_base", "frame1_inter_mad", "max_mad_first8",
                  "max_inter_mad_first8", "flags_first16", "num_read_frames"]
    with (out_dir / "target_startup_instability.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    worst = sorted(rows, key=lambda r: (r["startup_frames"], r["max_mad_first8"]), reverse=True)[:25]
    sample_rows = [r for r in rows if r["sampled_for_contact_sheet"] == "True"]
    summary = {
        "videos_found": len(paths),
        "videos_analyzed": len(rows),
        "errors": errors,
        "settings": vars(args),
        "startup_frame_counts": {str(i): sum(r["startup_frames"] == i for r in rows) for i in range(0, 17)},
        "count_startup_gt_4": sum(r["startup_frames"] > 4 for r in rows),
        "count_startup_gt_8": sum(r["startup_frames"] > 8 for r in rows),
        "sample_paths": [r["path"] for r in sample_rows],
        "worst": worst[:10],
    }
    (out_dir / "target_startup_instability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    make_contact_sheet([Path(r["path"]) for r in sample_rows], out_dir / "target_startup_random_sample_first12.jpg")
    make_contact_sheet([Path(r["path"]) for r in worst], out_dir / "target_startup_worst_first12.jpg")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
