#!/usr/bin/env python3
"""Convert MotionFix raw pose .npy files to EchoMotion motion .pt files."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation


def axis_angle_to_rot6d(axis_angle: np.ndarray) -> np.ndarray:
    flat = axis_angle.reshape(-1, 3)
    mats = Rotation.from_rotvec(flat).as_matrix().astype(np.float32)
    return mats[:, :, :2].reshape(*axis_angle.shape[:-1], 6)


def load_motionfix_pose(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    raw = np.load(path, allow_pickle=True).item()["pose"].astype(np.float32)
    trans = torch.from_numpy(raw[:, :3])
    rots = torch.from_numpy(raw[:, 3:].reshape(raw.shape[0], -1, 3))
    return trans, rots


def smplh_joints(
    body_model: smplx.SMPLHLayer,
    trans: torch.Tensor,
    rots: torch.Tensor,
    joint_count: int,
    hand_proxy_mode: str = "distal",
    hand_proxy_extension_ratio: float = 0.32,
) -> torch.Tensor:
    frame_count = rots.shape[0]
    
    try:
        device = next(body_model.parameters()).device
    except StopIteration:
        device = next(body_model.buffers()).device
    rots = rots.to(device)
    trans = trans.to(device)

    global_orient = torch.from_numpy(Rotation.from_rotvec(rots[:, 0].cpu().numpy()).as_matrix()).to(device=device, dtype=trans.dtype).unsqueeze(1).contiguous()
    body_pose = torch.from_numpy(Rotation.from_rotvec(rots[:, 1:22].reshape(-1, 3).cpu().numpy()).as_matrix()).to(device=device, dtype=trans.dtype).reshape(frame_count, 21, 3, 3).contiguous()
    remaining = rots[:, 22:]

    kwargs = {
        "global_orient": global_orient,
        "body_pose": body_pose,
        "transl": trans.contiguous(),
        "betas": torch.zeros(frame_count, 10, dtype=trans.dtype, device=device),
    }
    kwargs["left_hand_pose"] = identity_hand_pose(frame_count, trans.dtype, device)
    kwargs["right_hand_pose"] = identity_hand_pose(frame_count, trans.dtype, device)
    if remaining.shape[1] >= 30:
        kwargs["left_hand_pose"] = axis_angle_tensor_to_mats(remaining[:, :15]).to(device)
        kwargs["right_hand_pose"] = axis_angle_tensor_to_mats(remaining[:, 15:30]).to(device)

    with torch.no_grad():
        out = body_model(pose2rot=True, **kwargs)
    joints = out.joints.detach().cpu()
    if joint_count == 24:
        # SMPLH first 22 joints are body joints through wrists. EchoMotion expects
        # 24 body joints, so add hand proxies instead of SMPLH jaw/eye joints.
        if hand_proxy_mode == "wrist":
            left_hand = joints[:, 20:21]
            right_hand = joints[:, 21:22]
        elif hand_proxy_mode == "distal":
            left_hand = forearm_hand_proxy(joints, elbow_idx=18, wrist_idx=20, extension_ratio=hand_proxy_extension_ratio)
            right_hand = forearm_hand_proxy(joints, elbow_idx=19, wrist_idx=21, extension_ratio=hand_proxy_extension_ratio)
        else:
            raise ValueError(f"Unknown hand_proxy_mode: {hand_proxy_mode}")
        return torch.cat([joints[:, :22], left_hand, right_hand], dim=1)
    return joints[:, :joint_count]


def smooth_proxy(proxy: torch.Tensor) -> torch.Tensor:
    if proxy.shape[0] < 3:
        return proxy
    out = proxy.clone()
    out[1:-1] = 0.25 * proxy[:-2] + 0.50 * proxy[1:-1] + 0.25 * proxy[2:]
    return out


def forearm_hand_proxy(
    joints: torch.Tensor,
    elbow_idx: int,
    wrist_idx: int,
    extension_ratio: float = 0.32,
    min_extension: float = 0.045,
    max_extension: float = 0.135,
) -> torch.Tensor:
    elbow = joints[:, elbow_idx : elbow_idx + 1]
    wrist = joints[:, wrist_idx : wrist_idx + 1]
    forearm = wrist - elbow
    length = torch.linalg.norm(forearm, dim=-1, keepdim=True).clamp_min(1e-6)
    direction = forearm / length
    extension = (length * extension_ratio).clamp(min=min_extension, max=max_extension)
    proxy = wrist + direction * extension
    return smooth_proxy(proxy)


def to_echomotion_motion(
    trans: torch.Tensor,
    rots: torch.Tensor,
    joints: torch.Tensor,
    body_joint_count: int = 24,
) -> torch.Tensor:
    """Build EchoMotion global-motion-with-shape representation.

    EchoMotion expects:
      body rot6d, joints, joint velocity, root rot6d, root rot velocity,
      translation, translation velocity, betas.
    """

    frame_count = rots.shape[0]
    if body_joint_count != 24:
        raise ValueError("This converter currently targets EchoMotion's 24-joint body format.")
    if rots.shape[1] < 22:
        raise ValueError(f"Expected MotionFix root + 21 body joints, got {rots.shape[1]} joints")

    rots_np = rots.numpy()
    global_aa = rots_np[:, 0]
    body_aa = rots_np[:, 1:22]

    global_mats = Rotation.from_rotvec(global_aa.reshape(-1, 3)).as_matrix().astype(np.float32)
    global_rot6d = torch.from_numpy(global_mats[:, :, :2].reshape(frame_count, 6))
    global_vel_mats = np.matmul(global_mats[1:], np.swapaxes(global_mats[:-1], -1, -2))
    global_vel6d = torch.from_numpy(global_vel_mats[:, :, :2].reshape(frame_count - 1, 6))

    body_rot6d_21 = torch.from_numpy(axis_angle_to_rot6d(body_aa).reshape(frame_count, -1))
    identity_aa = np.zeros((frame_count, 2, 3), dtype=np.float32)
    body_rot6d_pad = torch.from_numpy(axis_angle_to_rot6d(identity_aa).reshape(frame_count, -1))
    body_rot6d = torch.cat([body_rot6d_21, body_rot6d_pad], dim=-1)
    joints = joints[:, :body_joint_count].reshape(frame_count, -1)
    joints_vel = joints[1:] - joints[:-1]
    trans_vel = trans[1:] - trans[:-1]
    betas = torch.zeros(frame_count - 1, 10, dtype=torch.float32)

    return torch.cat(
        [
            body_rot6d[:-1],
            joints[:-1],
            joints_vel,
            global_rot6d[:-1],
            global_vel6d,
            trans[:-1],
            trans_vel,
            betas,
        ],
        dim=-1,
    ).float()


SMPLX_ROOT = torch.tensor([[0.0031, -0.3514, 0.0120]], dtype=torch.float32)
FACE_JOINT_INDX = (2, 1, 17, 16)


def axis_angle_tensor_to_mats(axis_angle: torch.Tensor) -> torch.Tensor:
    frame_count = axis_angle.shape[0]
    mats = Rotation.from_rotvec(axis_angle.reshape(-1, 3).detach().cpu().numpy()).as_matrix()
    return torch.from_numpy(mats.astype(np.float32)).reshape(frame_count, -1, 3, 3)


def mat_tensor_to_axis_angle(mats: torch.Tensor) -> torch.Tensor:
    if mats.ndim == 4 and mats.shape[1] == 1:
        mats = mats[:, 0]
    rotvec = Rotation.from_matrix(mats.detach().cpu().numpy()).as_rotvec().astype(np.float32)
    return torch.from_numpy(rotvec).reshape(*mats.shape[:-2], 3)


def identity_hand_pose(frame_count: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.eye(3, dtype=dtype, device=device).reshape(1, 1, 3, 3).repeat(frame_count, 15, 1, 1)


def echomotion_extrinsic(frame_count: int) -> torch.Tensor:
    identity_rot6d = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32)
    zero_trans = torch.zeros(3, dtype=torch.float32)
    return torch.cat([identity_rot6d, zero_trans]).reshape(1, 9).repeat(frame_count, 1)


def output_name(input_path: Path) -> str:
    stem = input_path.stem
    if "input_source" not in stem and "expected_gt_target" not in stem:
        return f"{stem}.pt"

    match = re.match(r"(?P<sample>\d+)_(?P<kind>input_source|expected_gt_target)_prompt-(?P<prompt>.+)", stem)
    if not match:
        return f"{stem}.pt"

    role = "source" if match.group("kind") == "input_source" else "target"
    prompt = re.sub(r"[^a-zA-Z0-9]+", "_", match.group("prompt")).strip("_").lower()
    return f"motionfix_{match.group('sample')}_{role}_{prompt}.pt"


def with_name_suffix(filename: str, suffix: str) -> str:
    if not suffix:
        return filename
    path = Path(filename)
    return f"{path.stem}{suffix}{path.suffix}"


def get_transform_dart(joints: torch.Tensor) -> torch.Tensor:
    r_hip, l_hip, _sdr_r, _sdr_l = FACE_JOINT_INDX
    joints_0 = joints[0]
    x_axis = joints_0[r_hip] - joints_0[l_hip]
    x_axis[2] = 0
    x_axis = x_axis / torch.clamp(torch.norm(x_axis), min=1e-8)
    z_axis = torch.tensor([0, 0, 1], dtype=torch.float32)
    y_axis = torch.cross(z_axis, x_axis, dim=-1)
    y_axis = y_axis / torch.clamp(torch.norm(y_axis), min=1e-8)
    return torch.stack([x_axis, y_axis, z_axis], dim=1).T


def apply_global_rotation(
    trans: torch.Tensor,
    rots: torch.Tensor,
    joints: torch.Tensor,
    rotation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    global_mats = axis_angle_tensor_to_mats(rots[:, 0])
    adjusted_global = torch.matmul(rotation[None], global_mats)
    rots = rots.clone()
    rots[:, 0] = mat_tensor_to_axis_angle(adjusted_global)

    trans = trans + SMPLX_ROOT
    trans = torch.matmul(rotation[None], trans[..., None]).squeeze(-1)
    trans = trans - SMPLX_ROOT
    joints = torch.matmul(rotation[None, None], joints[..., None]).squeeze(-1)
    return trans, rots, joints


def canonicalize_dart(
    trans: torch.Tensor,
    rots: torch.Tensor,
    joints: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rotation = get_transform_dart(joints)
    trans, rots, joints = apply_global_rotation(trans, rots, joints, rotation)
    delta_transl = -joints[0, 0:1]
    joints = joints + delta_transl[None]
    trans = trans + delta_transl
    return trans, rots, joints


def convert_file(
    input_path: Path,
    output_path: Path,
    body_model: smplx.SMPLHLayer,
    center_root: bool = False,
    canonicalize: bool = False,
    include_local: bool = False,
    local_from_canonical: bool = False,
    hand_proxy_mode: str = "distal",
    hand_proxy_extension_ratio: float = 0.32,
) -> None:
    trans, rots = load_motionfix_pose(input_path)
    if center_root:
        trans = trans - trans[0:1]
    joints = smplh_joints(
        body_model,
        trans,
        rots,
        joint_count=24,
        hand_proxy_mode=hand_proxy_mode,
        hand_proxy_extension_ratio=hand_proxy_extension_ratio,
    )
    local_motion = to_echomotion_motion(trans, rots, joints, body_joint_count=24)
    if canonicalize:
        trans, rots, joints = canonicalize_dart(trans, rots, joints)
    motion = to_echomotion_motion(trans, rots, joints, body_joint_count=24)
    if include_local:
        if local_from_canonical:
            local_motion = motion
        motion = torch.cat([motion[:, :-10], local_motion[:, 138:]], dim=-1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "motion": motion,
            "extrinsic": echomotion_extrinsic(motion.shape[0]),
            "intrinsic": torch.eye(3, dtype=torch.float32),
        },
        output_path,
    )
    print(f"{input_path} -> {output_path} {tuple(motion.shape)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smplh-root", type=Path, default=Path("MotionFix/data/body_models"))
    parser.add_argument("--output-dir", type=Path, default=Path("EchoMotion/dataset/motionfix/motions"))
    parser.add_argument("--center-root", action="store_true", help="Subtract the first-frame root translation before conversion.")
    parser.add_argument("--canonicalize-dart", action="store_true", help="Align first-frame body direction to EchoMotion/DART canonical coordinates.")
    parser.add_argument("--include-local", action="store_true", help="Emit EchoMotion's 472-dim extracted format: canonical global branch plus local-motion tail.")
    parser.add_argument("--local-from-canonical", action="store_true", help="When using --include-local, also use the canonicalized motion for the local tail.")
    parser.add_argument("--name-suffix", default="", help="Append a suffix before .pt in each generated filename.")
    parser.add_argument("--hand-proxy-mode", choices=["wrist", "distal"], default="distal", help="How to create EchoMotion's extra left_hand/right_hand proxy joints.")
    parser.add_argument("--hand-proxy-extension-ratio", type=float, default=0.32, help="For --hand-proxy-mode distal, place hand proxy this fraction of forearm length beyond the wrist.")
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()

    body_model = smplx.SMPLHLayer(
        str(args.smplh_root / "smplh"),
        model_type="smplh",
        gender="neutral",
        ext="npz",
        use_pca=False,
        flat_hand_mean=True,
    )
    body_model.eval()

    for input_path in args.inputs:
        name = with_name_suffix(output_name(input_path), args.name_suffix)
        convert_file(
            input_path,
            args.output_dir / name,
            body_model,
            center_root=args.center_root,
            canonicalize=args.canonicalize_dart,
            include_local=args.include_local,
            local_from_canonical=args.local_from_canonical,
            hand_proxy_mode=args.hand_proxy_mode,
            hand_proxy_extension_ratio=args.hand_proxy_extension_ratio,
        )


if __name__ == "__main__":
    main()
