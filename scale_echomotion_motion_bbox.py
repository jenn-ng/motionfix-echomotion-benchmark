#!/usr/bin/env python3
"""BBox-aware EchoMotion motion scaling for framing experiments.

This estimates a scale from the 3D joint bounding box in an EchoMotion
motion tensor, then applies it to joints/translation/velocities. It is a
more principled replacement for a fixed apparent zoom factor like 0.55.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


JOINT_NUM = 24
GLOBAL_WITH_SHAPE = JOINT_NUM * 12 + 12 + 10
LOCAL_WITH_SHAPE = JOINT_NUM * 18 + 30 + 10
LOCAL_IDX_BIAS = JOINT_NUM * 6 + 18


def motion_idx_bias(motion: torch.Tensor) -> int:
    if motion.shape[1] == GLOBAL_WITH_SHAPE:
        return 0
    if motion.shape[1] == LOCAL_WITH_SHAPE:
        return LOCAL_IDX_BIAS
    raise ValueError(f"Unsupported motion shape {tuple(motion.shape)}")


def field_slices(idx_bias: int) -> dict[str, slice]:
    joints_start = idx_bias + JOINT_NUM * 6 - 6
    joints_end = idx_bias + JOINT_NUM * 9 - 6
    joints_vel_end = idx_bias + JOINT_NUM * 12 - 6
    trans_start = idx_bias + JOINT_NUM * 12 + 6
    trans_end = idx_bias + JOINT_NUM * 12 + 9
    return {
        "joints": slice(joints_start, joints_end),
        "joints_vel": slice(joints_end, joints_vel_end),
        "transl": slice(trans_start, trans_end),
        "transl_vel": slice(trans_end, trans_end + 3),
    }


def bbox_stats(joints: torch.Tensor) -> dict[str, list[float]]:
    mins = joints.amin(dim=(0, 1))
    maxs = joints.amax(dim=(0, 1))
    span = maxs - mins
    center = (mins + maxs) * 0.5
    return {
        "min": [round(float(v), 6) for v in mins],
        "max": [round(float(v), 6) for v in maxs],
        "span": [round(float(v), 6) for v in span],
        "center": [round(float(v), 6) for v in center],
    }


def choose_scale(
    span: torch.Tensor,
    target_span: torch.Tensor,
    margin: float,
    min_scale: float,
    max_scale: float,
) -> tuple[float, list[float]]:
    safe_span = torch.clamp(span, min=1e-8)
    candidates = (target_span * margin) / safe_span
    scale = float(torch.min(candidates).item())
    scale = max(min_scale, min(max_scale, scale))
    return scale, [round(float(v), 6) for v in candidates]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target-span-x", type=float, default=0.75)
    parser.add_argument("--target-span-y", type=float, default=0.32)
    parser.add_argument("--target-span-z", type=float, default=0.95)
    parser.add_argument("--margin", type=float, default=0.95)
    parser.add_argument("--min-scale", type=float, default=0.45)
    parser.add_argument("--max-scale", type=float, default=0.75)
    parser.add_argument("--anchor-joint", type=int, default=0)
    parser.add_argument(
        "--center-xy",
        action="store_true",
        help="After scaling, shift x/y bbox center to the first-frame anchor joint x/y.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print bbox/scale report; do not write output.",
    )
    args = parser.parse_args()

    data = torch.load(args.input, map_location="cpu")
    motion = torch.as_tensor(data["motion"]).float().clone()
    fields = field_slices(motion_idx_bias(motion))

    joints = motion[:, fields["joints"]].reshape(motion.shape[0], JOINT_NUM, 3)
    joints_vel = motion[:, fields["joints_vel"]].reshape(motion.shape[0], JOINT_NUM, 3)
    transl = motion[:, fields["transl"]]
    transl_vel = motion[:, fields["transl_vel"]]

    before = bbox_stats(joints)
    span = joints.amax(dim=(0, 1)) - joints.amin(dim=(0, 1))
    target_span = torch.tensor(
        [args.target_span_x, args.target_span_y, args.target_span_z],
        dtype=torch.float32,
    )
    scale, candidates = choose_scale(
        span,
        target_span,
        args.margin,
        args.min_scale,
        args.max_scale,
    )

    anchor = joints[0:1, args.anchor_joint : args.anchor_joint + 1].clone()
    joints_scaled = anchor + (joints - anchor) * scale
    transl_scaled = anchor.reshape(1, 3) + (transl - anchor.reshape(1, 3)) * scale

    shift = torch.zeros(3)
    if args.center_xy:
        scaled_min = joints_scaled.amin(dim=(0, 1))
        scaled_max = joints_scaled.amax(dim=(0, 1))
        scaled_center = (scaled_min + scaled_max) * 0.5
        anchor_xy = anchor.reshape(3)[:2]
        shift[:2] = anchor_xy - scaled_center[:2]
        joints_scaled = joints_scaled + shift.reshape(1, 1, 3)
        transl_scaled = transl_scaled + shift.reshape(1, 3)

    after = bbox_stats(joints_scaled)
    report = {
        "input": str(args.input),
        "output": str(args.output),
        "motion_shape": list(motion.shape),
        "target_span": [args.target_span_x, args.target_span_y, args.target_span_z],
        "margin": args.margin,
        "min_scale": args.min_scale,
        "max_scale": args.max_scale,
        "scale_candidates_xyz": candidates,
        "chosen_scale": round(scale, 6),
        "anchor_joint": args.anchor_joint,
        "center_xy": bool(args.center_xy),
        "applied_shift_xyz": [round(float(v), 6) for v in shift],
        "bbox_before": before,
        "bbox_after": after,
    }

    print(json.dumps(report, indent=2))
    if args.dry_run:
        return

    motion[:, fields["joints"]] = joints_scaled.reshape(motion.shape[0], -1)
    motion[:, fields["joints_vel"]] = (joints_vel * scale).reshape(motion.shape[0], -1)
    motion[:, fields["transl"]] = transl_scaled
    motion[:, fields["transl_vel"]] = transl_vel * scale

    out = dict(data)
    out["motion"] = motion
    out["bbox_scale_report"] = report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)


if __name__ == "__main__":
    main()
