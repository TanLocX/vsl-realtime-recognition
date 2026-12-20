"""MediaPipe Holistic -> VRM 1.0 Normalized Bone Quaternion Retargeter.

Used for BOTH:
  1) Extracting real 3D sign language motion clips from MP4/WebM videos (including the 29 QIPEDC
     Vietnamese alphabet videos in KLTN_1.2/data/imported_videos/alphabet_qipedc/).
  2) Live webcam mirror streaming over WebSocket (/ws/webcam) with EMA quaternion smoothing.

Coordinate mapping (verified empirically against VRM 1.0 and QIPEDC video D0489.mp4):
  MediaPipe pose_world_landmarks: +X = person's left, +Y = down, +Z = away from camera
  VRM 1.0 Normalized coordinates: +X = character's left, +Y = up,   +Z = forward toward camera
  Therefore: v_vrm = [lm.x, -lm.y, -lm.z]  (proper rotation, det = +1!)
  Image-space hands/face: scale by frame dimensions [lm.x * W, -lm.y * H, -lm.z * W].
  Note: mp.solutions.holistic left_hand_landmarks / right_hand_landmarks are already anatomical
  (person's left / person's right) on un-flipped frames.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
ALPHABET_DIR = BASE_DIR / "motion_clips" / "alphabet"
QIPEDC_MANIFEST = Path(r"D:\vscode\code\KLTN_1.2\data\alphabet_npy\manifest.json")
QIPEDC_VIDEO_DIR = Path(r"D:\vscode\code\KLTN_1.2\data\imported_videos\alphabet_qipedc")


def _normalize(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        if fallback is not None:
            return fallback.copy()
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _euler_xyz_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
    """Intrinsic XYZ Euler -> normalized quaternion [x, y, z, w]."""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    q = np.array(
        [
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
            cx * cy * cz - sx * sy * sz,
        ],
        dtype=np.float64,
    )
    return _normalize(q, np.array([0.0, 0.0, 0.0, 1.0]))


def mat3_to_quat(m: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper rotation matrix to normalized quaternion [x, y, z, w] (Shepperd's method)."""
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return _normalize(q, np.array([0.0, 0.0, 0.0, 1.0]))


def _mat3_to_euler_xyz(m: np.ndarray) -> tuple[float, float, float]:
    """Extract intrinsic XYZ Euler angles (radians) matching Three.js Euler('XYZ')."""
    sy = _clamp(float(m[0, 2]), -1.0, 1.0)
    ry = math.asin(sy)
    if abs(sy) < 0.99999:
        rx = math.atan2(float(-m[1, 2]), float(m[2, 2]))
        rz = math.atan2(float(-m[0, 1]), float(m[0, 0]))
    else:
        rx = math.atan2(float(m[2, 1]), float(m[1, 1]))
        rz = 0.0
    return rx, ry, rz


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    a = _normalize(q0, np.array([0.0, 0.0, 0.0, 1.0]))
    b = _normalize(q1, np.array([0.0, 0.0, 0.0, 1.0]))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return _normalize(a + t * (b - a))
    theta_0 = math.acos(_clamp(dot, -1.0, 1.0))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return _normalize(s0 * a + s1 * b)


def _basis(x_axis: np.ndarray, y_axis: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
    return np.column_stack([x_axis, y_axis, z_axis])


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    nu = _normalize(u)
    nv = _normalize(v)
    return math.acos(_clamp(float(np.dot(nu, nv)), -1.0, 1.0))


def _make_relaxed_arm_quats(side: str) -> dict[str, np.ndarray]:
    is_right = side == "right"
    s = 1.0 if is_right else -1.0
    prefix = "right" if is_right else "left"
    out = {
        f"{prefix}UpperArm": _euler_xyz_to_quat(0.05, s * 0.10, s * 1.24),
        f"{prefix}LowerArm": _euler_xyz_to_quat(0.0, s * 0.24, 0.0),
        f"{prefix}Hand": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
    }
    out.update(_make_relaxed_finger_quats(side))
    return out


def _make_relaxed_finger_quats(side: str) -> dict[str, np.ndarray]:
    is_right = side == "right"
    s = 1.0 if is_right else -1.0
    prefix = "right" if is_right else "left"
    curls = {
        "Thumb": (0.18, 0.12, 0.10),
        "Index": (0.18, 0.22, 0.16),
        "Middle": (0.24, 0.28, 0.18),
        "Ring": (0.30, 0.34, 0.20),
        "Little": (0.34, 0.38, 0.22),
    }
    out: dict[str, np.ndarray] = {}
    for finger, (c1, c2, c3) in curls.items():
        if finger == "Thumb":
            out[f"{prefix}ThumbMetacarpal"] = _euler_xyz_to_quat(c1 * 0.45, -s * c1 * 0.55, s * c1 * 0.15)
            out[f"{prefix}ThumbProximal"] = _euler_xyz_to_quat(c2 * 0.55, -s * c2 * 0.28, s * c2 * 0.12)
            out[f"{prefix}ThumbDistal"] = _euler_xyz_to_quat(c3 * 0.60, -s * c3 * 0.20, 0.0)
        else:
            out[f"{prefix}{finger}Proximal"] = _euler_xyz_to_quat(0.0, 0.0, s * c1)
            out[f"{prefix}{finger}Intermediate"] = _euler_xyz_to_quat(0.0, 0.0, s * c2)
            out[f"{prefix}{finger}Distal"] = _euler_xyz_to_quat(0.0, 0.0, s * c3)
    return out


def _neutral_pose_quats() -> dict[str, np.ndarray]:
    pose = {
        "spine": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        "chest": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        "neck": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        "head": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
    }
    pose.update(_make_relaxed_arm_quats("right"))
    pose.update(_make_relaxed_arm_quats("left"))
    return pose


class _SimpleLM:
    __slots__ = ("x", "y", "z", "visibility")

    def __init__(self, x: float, y: float, z: float, visibility: float = 1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


class _SimpleLMList:
    __slots__ = ("landmark",)

    def __init__(self, landmark: list[_SimpleLM]):
        self.landmark = landmark


def _mirror_pose_lms(pose_lms):
    """Mirror pose_world_landmarks across YZ plane and swap left/right anatomical indices."""
    out = [
        _SimpleLM(-lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0))
        for lm in pose_lms
    ]
    swap_pairs = (
        (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
        (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
        (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
    )
    for a, b in swap_pairs:
        if a < len(out) and b < len(out):
            out[a], out[b] = out[b], out[a]
    return out


def _mirror_hand_lms(hand_lms):
    if hand_lms is None:
        return None
    return _SimpleLMList([_SimpleLM(1.0 - lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)) for lm in hand_lms.landmark])


def _mirror_face_lms(face_lms):
    if face_lms is None:
        return None
    out = [_SimpleLM(1.0 - lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)) for lm in face_lms.landmark]
    for a, b in ((454, 234), (105, 334), (159, 386), (61, 291)):
        if a < len(out) and b < len(out):
            out[a], out[b] = out[b], out[a]
    return _SimpleLMList(out)


def _blend_pose_dicts(pose_a: dict[str, np.ndarray], pose_b: dict[str, np.ndarray], t: float) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    keys = set(pose_a.keys()) | set(pose_b.keys())
    for k in keys:
        qa = pose_a.get(k, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
        qb = pose_b.get(k, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
        out[k] = _quat_slerp(qa, qb, t)
    return out


REF_TIP_TO_WRIST = {
    "Index": 1.92,
    "Middle": 2.00,
    "Ring": 1.88,
    "Little": 1.60,
}


class _VRMRetargetMath:
    """Shared VRM 1.0 upper-body, finger, thumb, and face retargeting solver (zero MediaPipe instances)."""

    def __init__(self, smooth_alpha: float = 0.45):
        self.smooth_alpha = smooth_alpha
        self._prev_bones: dict[str, np.ndarray] | None = None
        self._prev_expr: dict[str, float] | None = None

    def reset_state(self) -> None:
        self._prev_bones = None
        self._prev_expr = None

    @staticmethod
    def _pose_pt(lms, idx: int) -> np.ndarray:
        lm = lms[idx]
        return np.array([lm.x, -lm.y, -lm.z], dtype=np.float64)

    @staticmethod
    def _img_pt(lms, idx: int, width: int, height: int) -> np.ndarray:
        lm = lms[idx]
        return np.array([lm.x * width, -lm.y * height, -lm.z * width], dtype=np.float64)

    def _solve_hand_basis(
        self, hand_lms, side: str, width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute anatomical VRM orthonormal basis (R_hand_world) plus palm normal and points."""
        pts = [self._img_pt(hand_lms, i, width, height) for i in range(21)]
        wrist = pts[0]
        idx_mcp = pts[5]
        mid_mcp = pts[9]
        pnk_mcp = pts[17]

        h_dir = _normalize(mid_mcp - wrist, np.array([-1.0 if side == "right" else 1.0, 0.0, 0.0]))
        h_across = _normalize(idx_mcp - pnk_mcp, np.array([0.0, 0.0, 1.0]))

        if side == "right":
            # Right hand in T-pose: fingers along -X, thumb toward +Z, palm facing -Y
            x_hand = -h_dir
            z_raw = h_across
            y_hand = _normalize(np.cross(z_raw, x_hand), np.array([0.0, 1.0, 0.0]))
            z_hand = _normalize(np.cross(x_hand, y_hand), np.array([0.0, 0.0, 1.0]))
        else:
            # Left hand in T-pose: fingers along +X, thumb toward +Z, palm facing -Y
            x_hand = h_dir
            z_raw = h_across
            y_hand = _normalize(np.cross(z_raw, x_hand), np.array([0.0, 1.0, 0.0]))
            z_hand = _normalize(np.cross(x_hand, y_hand), np.array([0.0, 0.0, 1.0]))

        # Note: back of hand = +y_hand, palm normal = -y_hand
        R_hand = _basis(x_hand, y_hand, z_hand)
        if np.linalg.det(R_hand) < 0:
            y_hand = -y_hand
            R_hand = _basis(x_hand, y_hand, z_hand)
        return R_hand, h_dir, z_hand, np.asarray(pts, dtype=np.float64)

    def _solve_fingers(
        self, pts: np.ndarray, side: str, h_dir: np.ndarray, palm_up: np.ndarray, z_hand: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Compute depth-invariant curl, splay, and thumb opposition for all 15 finger bones."""
        is_right = side == "right"
        s = 1.0 if is_right else -1.0
        prefix = "right" if is_right else "left"
        out: dict[str, np.ndarray] = {}

        palm_len = max(float(np.linalg.norm(pts[9] - pts[0])), 1e-6)
        palm_in = -palm_up

        finger_ids = {
            "Index": (0, 5, 6, 7, 8),
            "Middle": (0, 9, 10, 11, 12),
            "Ring": (0, 13, 14, 15, 16),
            "Little": (0, 17, 18, 19, 20),
        }

        for fname, (w_id, mcp_id, pip_id, dip_id, tip_id) in finger_ids.items():
            v_meta = _normalize(pts[mcp_id] - pts[w_id], h_dir)
            v_prox = _normalize(pts[pip_id] - pts[mcp_id], h_dir)
            v_mid = _normalize(pts[dip_id] - pts[pip_id], v_prox)
            v_dist = _normalize(pts[tip_id] - pts[dip_id], v_mid)

            # 3D joint angles (can under-report MCP bend when fingers point toward camera)
            curl_mcp_3d = math.atan2(float(np.dot(v_prox, palm_in)), float(np.dot(v_prox, v_meta)))
            curl_pip_3d = _angle_between(v_prox, v_mid)
            curl_dip_3d = _angle_between(v_mid, v_dist)

            # 2D-depth-invariant closure ratios (calibrated on QIPEDC A/B/C/L/O/V videos)
            seg_sum = (
                float(np.linalg.norm(pts[pip_id] - pts[mcp_id]))
                + float(np.linalg.norm(pts[dip_id] - pts[pip_id]))
                + float(np.linalg.norm(pts[tip_id] - pts[dip_id]))
                + 1e-6
            )
            straight = float(np.linalg.norm(pts[tip_id] - pts[mcp_id])) / seg_sum
            tw_ratio = float(np.linalg.norm(pts[tip_id] - pts[w_id])) / (palm_len * REF_TIP_TO_WRIST[fname])

            closure_tw = _clamp((0.95 - tw_ratio) / 0.52, 0.0, 1.0)
            closure_str = _clamp((0.95 - straight) / 0.50, 0.0, 1.0)
            closure = max(closure_tw, 0.70 * closure_str)

            if closure < 0.10:
                curl_mcp = _clamp(curl_mcp_3d, -0.10, 0.20)
                curl_pip = _clamp(curl_pip_3d, 0.0, 0.22)
                curl_dip = _clamp(curl_dip_3d, 0.0, 0.18)
            else:
                curl_mcp = _clamp(max(curl_mcp_3d, closure * 1.42), 0.0, 1.52)
                curl_pip = _clamp(max(curl_pip_3d, closure * 1.58), 0.0, 1.85)
                curl_dip = _clamp(max(curl_dip_3d, closure * 1.12), 0.0, 1.45)

            # Preserve finger splay when extended, attenuate cleanly when curled
            splay = math.atan2(float(np.dot(v_prox - h_dir, z_hand)), max(float(np.dot(v_prox, h_dir)), 0.1))
            splay = _clamp(splay, -0.28, 0.28)
            if closure > 0.35:
                splay *= _clamp(1.0 - (closure - 0.35) / 0.45, 0.15, 1.0)

            out[f"{prefix}{fname}Proximal"] = _euler_xyz_to_quat(0.0, splay, s * curl_mcp)
            out[f"{prefix}{fname}Intermediate"] = _euler_xyz_to_quat(0.0, 0.0, s * curl_pip)
            out[f"{prefix}{fname}Distal"] = _euler_xyz_to_quat(0.0, 0.0, s * curl_dip)

        # Thumb (1=CMC, 2=MCP, 3=IP, 4=TIP) with opposition & pinch ratios
        v_t0 = _normalize(pts[2] - pts[1], z_hand)
        v_t1 = _normalize(pts[3] - pts[2], v_t0)
        v_t2 = _normalize(pts[4] - pts[3], v_t1)

        t_mcp = _clamp(_angle_between(v_t0, v_t1), 0.0, 1.15)
        t_ip = _clamp(_angle_between(v_t1, v_t2), 0.0, 1.25)

        th_pinky = float(np.linalg.norm(pts[4] - pts[17])) / palm_len
        th_pinch_dist = min(
            float(np.linalg.norm(pts[4] - pts[8])),
            float(np.linalg.norm(pts[4] - pts[12])),
        ) / palm_len

        thumb_across = _clamp((1.15 - th_pinky) / 0.62, 0.0, 1.0)
        thumb_pinch = _clamp((0.52 - th_pinch_dist) / 0.40, 0.0, 1.0)
        opp = max(thumb_across, thumb_pinch * 0.90)

        out[f"{prefix}ThumbMetacarpal"] = _euler_xyz_to_quat(
            _clamp(0.10 + opp * 0.68, -0.05, 0.88),
            -s * (0.12 + opp * 0.62),
            s * opp * 0.22,
        )
        out[f"{prefix}ThumbProximal"] = _euler_xyz_to_quat(
            _clamp(max(t_mcp * 0.65, opp * 0.58), 0.0, 0.95),
            -s * opp * 0.32,
            s * opp * 0.12,
        )
        out[f"{prefix}ThumbDistal"] = _euler_xyz_to_quat(
            _clamp(max(t_ip * 0.75, thumb_pinch * 0.65 + thumb_across * 0.35), 0.0, 1.15),
            -s * opp * 0.18,
            0.0,
        )
        return out

    def _solve_arm(
        self,
        pose_lms,
        hand_lms,
        side: str,
        R_torso: np.ndarray,
        width: int,
        height: int,
    ) -> tuple[dict[str, np.ndarray], bool]:
        is_right = side == "right"
        prefix = "right" if is_right else "left"
        sh_idx, el_idx, wr_idx = (12, 14, 16) if is_right else (11, 13, 15)

        sh_vis = getattr(pose_lms[sh_idx], "visibility", 1.0)
        el_vis = getattr(pose_lms[el_idx], "visibility", 1.0)
        if sh_vis < 0.35 or el_vis < 0.30:
            return _make_relaxed_arm_quats(side), False

        sh = self._pose_pt(pose_lms, sh_idx)
        el = self._pose_pt(pose_lms, el_idx)
        wr = self._pose_pt(pose_lms, wr_idx)

        u = _normalize(el - sh, np.array([0.0, -1.0, 0.0]))
        f = _normalize(wr - el, u)

        # Build upper-arm frame using 2-bone elbow plane
        bend_cross = np.cross(u, f) if is_right else np.cross(f, u)
        bend_len = float(np.linalg.norm(bend_cross))
        default_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if bend_len > 0.14:
            y_hint = bend_cross / bend_len
            blend = _clamp((bend_len - 0.14) / 0.25, 0.0, 1.0)
            y_raw = _normalize(blend * y_hint + (1.0 - blend) * default_up, default_up)
        else:
            y_raw = default_up

        x_ua = -u if is_right else u
        if abs(float(np.dot(y_raw, x_ua))) > 0.96:
            y_raw = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        z_ua = _normalize(np.cross(x_ua, y_raw), np.array([0.0, 0.0, 1.0]))
        y_ua = _normalize(np.cross(z_ua, x_ua), default_up)
        R_ua_world = _basis(x_ua, y_ua, z_ua)

        has_hand = hand_lms is not None
        R_hand_world = None
        hand_dir = None
        hand_z = None
        hand_pts = None
        if has_hand:
            R_hand_world, hand_dir, hand_z, hand_pts = self._solve_hand_basis(hand_lms.landmark, side, width, height)

        x_la = -f if is_right else f
        if has_hand and hand_z is not None:
            z_hint = _normalize(0.45 * z_ua + 0.55 * hand_z, z_ua)
        else:
            z_hint = z_ua
        if abs(float(np.dot(z_hint, x_la))) > 0.96:
            z_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        y_la = _normalize(np.cross(z_hint, x_la), default_up)
        z_la = _normalize(np.cross(x_la, y_la), np.array([0.0, 0.0, 1.0]))
        R_la_world = _basis(x_la, y_la, z_la)

        R_ua_local = R_torso.T @ R_ua_world
        R_la_local = R_ua_world.T @ R_la_world

        out: dict[str, np.ndarray] = {
            f"{prefix}UpperArm": mat3_to_quat(R_ua_local),
            f"{prefix}LowerArm": mat3_to_quat(R_la_local),
        }

        if has_hand and R_hand_world is not None and hand_pts is not None and hand_dir is not None and hand_z is not None:
            R_h_local = R_la_world.T @ R_hand_world
            hrx, hry, hrz = _mat3_to_euler_xyz(R_h_local)
            max_w = 1.22
            out[f"{prefix}Hand"] = _euler_xyz_to_quat(
                _clamp(hrx, -max_w, max_w),
                _clamp(hry, -max_w, max_w),
                _clamp(hrz, -max_w, max_w),
            )
            palm_up = R_hand_world[:, 1]
            out.update(self._solve_fingers(hand_pts, side, hand_dir, palm_up, hand_z))
        else:
            out[f"{prefix}Hand"] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            out.update(_make_relaxed_finger_quats(side))

        return out, has_hand

    def _solve_head(self, pose_lms, face_lms, width: int, height: int) -> tuple[np.ndarray, dict[str, float]]:
        """Solve clamped head quaternion + facial expressions (aa, happy, surprised, angry)."""
        expr = {"aa": 0.0, "happy": 0.0, "surprised": 0.0, "angry": 0.0}
        if face_lms is not None:
            fl = face_lms.landmark
            left_ear = self._img_pt(fl, 454, width, height)
            right_ear = self._img_pt(fl, 234, width, height)
            forehead = self._img_pt(fl, 10, width, height)
            chin = self._img_pt(fl, 152, width, height)

            x_h = _normalize(left_ear - right_ear, np.array([1.0, 0.0, 0.0]))
            y_h = _normalize(forehead - chin, np.array([0.0, 1.0, 0.0]))
            z_h = _normalize(np.cross(x_h, y_h), np.array([0.0, 0.0, 1.0]))
            y_h = _normalize(np.cross(z_h, x_h), np.array([0.0, 1.0, 0.0]))
            R_h = _basis(x_h, y_h, z_h)

            mouth_w = float(np.linalg.norm(self._img_pt(fl, 291, width, height) - self._img_pt(fl, 61, width, height)))
            mouth_h = float(np.linalg.norm(self._img_pt(fl, 14, width, height) - self._img_pt(fl, 13, width, height)))
            if mouth_w > 1e-3:
                mar = mouth_h / mouth_w
                expr["aa"] = round(_clamp((mar - 0.08) * 3.0, 0.0, 0.9), 3)

            face_h = max(float(np.linalg.norm(forehead - chin)), 1.0)
            l_brow_gap = float(self._img_pt(fl, 105, width, height)[1] - self._img_pt(fl, 159, width, height)[1]) / face_h
            r_brow_gap = float(self._img_pt(fl, 334, width, height)[1] - self._img_pt(fl, 386, width, height)[1]) / face_h
            brow_gap = 0.5 * (l_brow_gap + r_brow_gap)
            expr["surprised"] = round(_clamp((brow_gap - 0.145) * 10.0, 0.0, 0.8), 3)
            expr["angry"] = round(_clamp((0.11 - brow_gap) * 10.0, 0.0, 0.6), 3)

            corner_y = 0.5 * (self._img_pt(fl, 61, width, height)[1] + self._img_pt(fl, 291, width, height)[1])
            center_y = float(self._img_pt(fl, 13, width, height)[1])
            smile_val = (corner_y - center_y) / face_h + 0.015
            expr["happy"] = round(_clamp(smile_val * 12.0, 0.0, 0.7), 3)
        else:
            nose = self._pose_pt(pose_lms, 0)
            l_ear = self._pose_pt(pose_lms, 7)
            r_ear = self._pose_pt(pose_lms, 8)
            ear_mid = 0.5 * (l_ear + r_ear)
            x_h = _normalize(l_ear - r_ear, np.array([1.0, 0.0, 0.0]))
            z_h = _normalize(nose - ear_mid, np.array([0.0, 0.0, 1.0]))
            y_h = _normalize(np.cross(z_h, x_h), np.array([0.0, 1.0, 0.0]))
            z_h = _normalize(np.cross(x_h, y_h), np.array([0.0, 0.0, 1.0]))
            R_h = _basis(x_h, y_h, z_h)

        rx, ry, rz = _mat3_to_euler_xyz(R_h)
        q_head = _euler_xyz_to_quat(
            _clamp(rx, -0.52, 0.52),
            _clamp(ry, -0.70, 0.70),
            _clamp(rz, -0.44, 0.44),
        )
        return q_head, expr

    def _solve_from_landmarks(
        self,
        pose_lms,
        left_hand_lms,
        right_hand_lms,
        face_lms,
        width: int,
        height: int,
        apply_ema: bool = True,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, bool]]:
        detected = {
            "pose": pose_lms is not None,
            "leftHand": left_hand_lms is not None,
            "rightHand": right_hand_lms is not None,
            "face": face_lms is not None,
        }

        if pose_lms is None:
            bones = self._prev_bones.copy() if (apply_ema and self._prev_bones is not None) else _neutral_pose_quats()
            expr = self._prev_expr.copy() if (apply_ema and self._prev_expr is not None) else {"aa": 0.0, "happy": 0.0, "surprised": 0.0, "angry": 0.0}
            return bones, expr, detected

        bones: dict[str, np.ndarray] = {
            "spine": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            "chest": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            "neck": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        }

        R_torso = np.eye(3, dtype=np.float64)
        l_hip_vis = getattr(pose_lms[23], "visibility", 0.0)
        r_hip_vis = getattr(pose_lms[24], "visibility", 0.0)
        if l_hip_vis > 0.55 and r_hip_vis > 0.55:
            sh_mid = 0.5 * (self._pose_pt(pose_lms, 11) + self._pose_pt(pose_lms, 12))
            hip_mid = 0.5 * (self._pose_pt(pose_lms, 23) + self._pose_pt(pose_lms, 24))
            l_sh = self._pose_pt(pose_lms, 11)
            r_sh = self._pose_pt(pose_lms, 12)
            x_t = _normalize(l_sh - r_sh, np.array([1.0, 0.0, 0.0]))
            y_t = _normalize(sh_mid - hip_mid, np.array([0.0, 1.0, 0.0]))
            z_t = _normalize(np.cross(x_t, y_t), np.array([0.0, 0.0, 1.0]))
            y_t = _normalize(np.cross(z_t, x_t), np.array([0.0, 1.0, 0.0]))
            rx, ry, rz = _mat3_to_euler_xyz(_basis(x_t, y_t, z_t))
            rx_c, ry_c, rz_c = _clamp(rx * 0.4, -0.22, 0.22), _clamp(ry * 0.4, -0.28, 0.28), _clamp(rz * 0.4, -0.22, 0.22)
            q_spine = _euler_xyz_to_quat(rx_c, ry_c, rz_c)
            bones["spine"] = q_spine
            x, y, z, qw = q_spine
            R_torso = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * qw), 2 * (x * z + y * qw)],
                    [2 * (x * y + z * qw), 1 - 2 * (x * x + z * z), 2 * (y * z - x * qw)],
                    [2 * (x * z - y * qw), 2 * (y * z + x * qw), 1 - 2 * (x * x + y * y)],
                ],
                dtype=np.float64,
            )

        q_head, expr = self._solve_head(pose_lms, face_lms, width, height)
        bones["head"] = q_head

        r_bones, _ = self._solve_arm(pose_lms, right_hand_lms, "right", R_torso, width, height)
        l_bones, _ = self._solve_arm(pose_lms, left_hand_lms, "left", R_torso, width, height)
        bones.update(r_bones)
        bones.update(l_bones)

        if apply_ema and self._prev_bones is not None:
            a = self.smooth_alpha
            bones = {k: _quat_slerp(self._prev_bones.get(k, q), q, a) for k, q in bones.items()}
        if apply_ema and self._prev_expr is not None:
            a = self.smooth_alpha
            expr = {k: round(a * expr.get(k, 0.0) + (1.0 - a) * self._prev_expr.get(k, 0.0), 3) for k in expr}

        self._prev_bones = bones
        self._prev_expr = expr
        return bones, expr, detected


class HolisticVRMRetargeter(_VRMRetargetMath):
    """Stateful MediaPipe Holistic -> VRM 1.0 retargeter for videos and live webcam streams."""

    def __init__(
        self,
        model_complexity: int = 1,
        smooth_alpha: float = 0.45,
        min_det: float = 0.5,
        min_track: float = 0.45,
    ):
        super().__init__(smooth_alpha=smooth_alpha)
        self._mp_holistic = mp.solutions.holistic
        self.holistic = self._mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            refine_face_landmarks=False,
            min_detection_confidence=min_det,
            min_tracking_confidence=min_track,
        )

    def close(self) -> None:
        self.holistic.close()

    def process_frame(self, frame_bgr: np.ndarray, apply_ema: bool = True) -> dict[str, Any]:
        """Run Holistic on a BGR frame and return VRM 1.0 bone quaternions + expressions + flags."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.holistic.process(rgb)

        pose_lms = res.pose_world_landmarks.landmark if res.pose_world_landmarks is not None else None
        bones, expr, detected = self._solve_from_landmarks(
            pose_lms=pose_lms,
            left_hand_lms=res.left_hand_landmarks,
            right_hand_lms=res.right_hand_landmarks,
            face_lms=res.face_landmarks,
            width=w,
            height=h,
            apply_ema=apply_ema,
        )
        return {
            "bones": {k: [round(float(c), 5) for c in v] for k, v in bones.items()},
            "expressions": expr,
            "detected": detected,
        }


class DynamicToVRMRetargeter(_VRMRetargetMath):
    """Zero-overhead VRM 1.0 retargeter reusing KLTN 1.1's DynamicKeypointExtractor outputs."""

    def __init__(self, smooth_alpha: float = 0.52):
        super().__init__(smooth_alpha=smooth_alpha)
        self._missing_l_count = 0
        self._missing_r_count = 0

    def reset_state(self) -> None:
        super().reset_state()
        self._missing_l_count = 0
        self._missing_r_count = 0

    @staticmethod
    def _assign_hands(hand_res, pose_img) -> tuple[Any, Any]:
        """Assign detected MediaPipe Hands to anatomical left/right hands (un-flipped frame)."""
        if not hand_res or not getattr(hand_res, "multi_hand_landmarks", None):
            return None, None

        hands = list(hand_res.multi_hand_landmarks)
        handedness = list(hand_res.multi_handedness) if getattr(hand_res, "multi_handedness", None) else []

        anat_left = None
        anat_right = None

        if pose_img is not None and len(pose_img) > 16:
            lw = (pose_img[15].x, pose_img[15].y)
            rw = (pose_img[16].x, pose_img[16].y)
            best_l_d = float("inf")
            best_r_d = float("inf")
            for h_lms in hands:
                wx, wy = h_lms.landmark[0].x, h_lms.landmark[0].y
                dl = math.hypot(wx - lw[0], wy - lw[1])
                dr = math.hypot(wx - rw[0], wy - rw[1])
                if dl <= dr:
                    if anat_left is None or dl < best_l_d:
                        anat_left = h_lms
                        best_l_d = dl
                else:
                    if anat_right is None or dr < best_r_d:
                        anat_right = h_lms
                        best_r_d = dr
            return anat_left, anat_right

        # Fallback to MediaPipe handedness (un-flipped frame: Right label = anatomical left)
        best_l_s, best_r_s = -1.0, -1.0
        for idx, h_lms in enumerate(hands):
            if idx >= len(handedness):
                continue
            cls = handedness[idx].classification[0]
            if cls.label == "Right" and cls.score > best_l_s:
                anat_left, best_l_s = h_lms, cls.score
            elif cls.label == "Left" and cls.score > best_r_s:
                anat_right, best_r_s = h_lms, cls.score
        return anat_left, anat_right

    def solve(
        self,
        hand_res,
        pose_res,
        face_res,
        width: int,
        height: int,
        mirror: bool = True,
    ) -> dict[str, Any]:
        """Solve VRM 1.0 bone quaternions + expressions from existing KLTN 1.1 MediaPipe outputs."""
        pose_world = pose_res.pose_world_landmarks.landmark if (pose_res and pose_res.pose_world_landmarks) else None
        pose_img = pose_res.pose_landmarks.landmark if (pose_res and pose_res.pose_landmarks) else None
        face_lms = face_res.multi_face_landmarks[0] if (face_res and getattr(face_res, "multi_face_landmarks", None)) else None

        anat_left, anat_right = self._assign_hands(hand_res, pose_img)

        if mirror:
            pose_use = _mirror_pose_lms(pose_world) if pose_world is not None else None
            # Reflect X and swap left <-> right so avatar mirrors user intuitively
            left_hand_use = _mirror_hand_lms(anat_right)
            right_hand_use = _mirror_hand_lms(anat_left)
            face_use = _mirror_face_lms(face_lms)
        else:
            pose_use = pose_world
            left_hand_use = anat_left
            right_hand_use = anat_right
            face_use = face_lms

        bones, expr, detected = self._solve_from_landmarks(
            pose_lms=pose_use,
            left_hand_lms=left_hand_use,
            right_hand_lms=right_hand_use,
            face_lms=face_use,
            width=width,
            height=height,
            apply_ema=True,
        )

        # Gentle decay toward relaxed hand/arm pose when a hand drops out for > 8 frames
        self._missing_l_count = 0 if left_hand_use is not None else self._missing_l_count + 1
        self._missing_r_count = 0 if right_hand_use is not None else self._missing_r_count + 1

        if self._missing_l_count > 8:
            decay = _clamp((self._missing_l_count - 8) / 14.0, 0.0, 1.0)
            relaxed_l = _make_relaxed_arm_quats("left")
            for k, rq in relaxed_l.items():
                if k in bones and "UpperArm" not in k and "LowerArm" not in k:
                    bones[k] = _quat_slerp(bones[k], rq, decay * 0.45)
        if self._missing_r_count > 8:
            decay = _clamp((self._missing_r_count - 8) / 14.0, 0.0, 1.0)
            relaxed_r = _make_relaxed_arm_quats("right")
            for k, rq in relaxed_r.items():
                if k in bones and "UpperArm" not in k and "LowerArm" not in k:
                    bones[k] = _quat_slerp(bones[k], rq, decay * 0.45)

        self._prev_bones = bones

        return {
            "bones": {k: [round(float(c), 5) for c in v] for k, v in bones.items()},
            "expressions": expr,
            "detected": detected,
            "mirror": bool(mirror),
        }


def _smooth_quaternion_sequence(raw_frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply hemisphere sign alignment and 5-tap Gaussian quaternion smoothing across frames."""
    n = len(raw_frames)
    if n < 3:
        return raw_frames

    bone_keys = list(raw_frames[0]["bones"].keys())
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    half = len(kernel) // 2

    # Align consecutive signs per bone for shortest-arc averaging
    aligned: dict[str, np.ndarray] = {}
    for k in bone_keys:
        arr = np.array([f["bones"][k] for f in raw_frames], dtype=np.float64)
        for i in range(1, n):
            if float(np.dot(arr[i - 1], arr[i])) < 0.0:
                arr[i] = -arr[i]
        aligned[k] = arr

    smoothed_frames: list[dict[str, Any]] = []
    expr_keys = list(raw_frames[0].get("expressions", {}).keys())
    for i in range(n):
        new_bones: dict[str, list[float]] = {}
        for k in bone_keys:
            acc = np.zeros(4, dtype=np.float64)
            w_sum = 0.0
            for j in range(-half, half + 1):
                idx = min(max(i + j, 0), n - 1)
                wt = float(kernel[j + half])
                acc += wt * aligned[k][idx]
                w_sum += wt
            q = _normalize(acc / max(w_sum, 1e-6), np.array([0.0, 0.0, 0.0, 1.0]))
            new_bones[k] = [round(float(c), 5) for c in q]

        new_expr: dict[str, float] = {}
        for ek in expr_keys:
            val = 0.0
            for j in range(-half, half + 1):
                idx = min(max(i + j, 0), n - 1)
                val += float(kernel[j + half]) * float(raw_frames[idx]["expressions"].get(ek, 0.0))
            new_expr[ek] = round(val, 3)

        smoothed_frames.append({"t": raw_frames[i]["t"], "bones": new_bones, "expressions": new_expr})

    return smoothed_frames


def extract_clip_from_video(
    video_path: str | Path,
    gloss: str,
    display_vi: str | None = None,
    category: str = "custom",
    target_fps: float = 20.0,
    max_seconds: float = 8.0,
) -> dict[str, Any]:
    """Extract a smoothed, trimmed VRM 1.0 motion clip JSON from an MP4/WebM video."""
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vpath}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if src_fps <= 1.0 or math.isnan(src_fps):
        src_fps = 25.0
    step = max(1, int(round(src_fps / target_fps)))
    eff_fps = src_fps / step
    max_src_frames = int(src_fps * max_seconds)

    retargeter = HolisticVRMRetargeter(model_complexity=1, smooth_alpha=0.55)
    raw_frames: list[dict[str, Any]] = []
    hand_present: list[bool] = []
    src_idx = 0

    try:
        while cap.isOpened() and src_idx < max_src_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if src_idx % step == 0:
                res = retargeter.process_frame(frame, apply_ema=False)
                raw_frames.append(
                    {
                        "t": round(len(raw_frames) / eff_fps, 4),
                        "bones": res["bones"],
                        "expressions": res["expressions"],
                    }
                )
                det = res["detected"]
                hand_present.append(bool(det["leftHand"] or det["rightHand"]))
            src_idx += 1
    finally:
        retargeter.close()
        cap.release()

    if not raw_frames:
        raise RuntimeError(f"No frames extracted from {vpath}")

    # Trim dead frames at start/end where neither hand is detected (keep 3-frame margin)
    active_indices = [i for i, hp in enumerate(hand_present) if hp]
    if active_indices:
        start_i = max(0, active_indices[0] - 3)
        end_i = min(len(raw_frames), active_indices[-1] + 4)
        trimmed = raw_frames[start_i:end_i]
        hand_ratio = len(active_indices) / len(raw_frames)
    else:
        trimmed = raw_frames
        hand_ratio = 0.0

    # Re-zero timestamps
    for idx, f in enumerate(trimmed):
        f["t"] = round(idx / eff_fps, 4)

    smoothed = _smooth_quaternion_sequence(trimmed)
    duration = round(smoothed[-1]["t"] if len(smoothed) > 1 else 0.5, 3)

    return {
        "gloss": gloss,
        "display_vi": display_vi or gloss,
        "category": category,
        "source": "mediapipe_holistic_video",
        "source_video": vpath.name,
        "fps": round(eff_fps, 2),
        "duration": max(duration, 0.35),
        "nmm": [],
        "hand_ratio": round(hand_ratio, 3),
        "description_vi": f"Trích xuất trực tiếp từ video {vpath.name} bằng MediaPipe Holistic (poseWorldLandmarks + Hands + FaceMesh).",
        "frames": smoothed,
    }


def build_qipedc_alphabet_clips() -> None:
    """Extract 29 real 3D Vietnamese alphabet clips from cached QIPEDC videos."""
    if not QIPEDC_MANIFEST.exists():
        raise FileNotFoundError(f"Missing QIPEDC manifest: {QIPEDC_MANIFEST}")

    manifest = json.loads(QIPEDC_MANIFEST.read_text(encoding="utf-8"))
    ALPHABET_DIR.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    low_hand: list[str] = []

    for entry in manifest["classes"]:
        folder = entry["folder"]  # e.g. chu_a
        vi_char = entry["vietnamese_char"]
        qids: list[str] = entry["qipedc_ids"]
        # Pick canonical video: prefer Southern/neutral 'N' or single base video
        chosen_id = next((q for q in qids if q.endswith("N")), qids[0])
        video_path = QIPEDC_VIDEO_DIR / f"{chosen_id}.mp4"
        if not video_path.exists():
            # Fallback to any available id for this letter
            found = next((QIPEDC_VIDEO_DIR / f"{q}.mp4" for q in qids if (QIPEDC_VIDEO_DIR / f"{q}.mp4").exists()), None)
            if found is None:
                print(f"[SKIP] {folder} ('{vi_char}'): no local video in {qids}")
                continue
            video_path = found
            chosen_id = found.stem

        clip = extract_clip_from_video(
            video_path=video_path,
            gloss=folder,
            display_vi=f"Chữ {vi_char.upper()}",
            category="alphabet",
            target_fps=20.0,
        )
        out_path = ALPHABET_DIR / f"{folder}.json"
        out_path.write_text(json.dumps(clip, ensure_ascii=False), encoding="utf-8")
        ok_count += 1
        if clip["hand_ratio"] < 0.35:
            low_hand.append(f"{folder}({chosen_id}:{clip['hand_ratio']:.2f})")
        print(
            f"[{ok_count:02d}/29] {folder:8s} ('{vi_char}') <- {chosen_id}.mp4 | "
            f"frames={len(clip['frames']):2d} | dur={clip['duration']:.2f}s | hand_ratio={clip['hand_ratio']:.2f}"
        )

    print(f"\nDONE: Extracted {ok_count}/29 QIPEDC alphabet clips -> {ALPHABET_DIR}")
    if low_hand:
        print(f"WARNING low hand_ratio clips: {', '.join(low_hand)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract VRM 1.0 3D motion clips via MediaPipe Holistic")
    parser.add_argument("--video", type=str, help="Path to input MP4/WebM video")
    parser.add_argument("--gloss", type=str, default="custom_sign", help="Gloss id for output clip")
    parser.add_argument("--display-vi", type=str, default=None, help="Display label in Vietnamese")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path")
    parser.add_argument("--fps", type=float, default=20.0, help="Target clip FPS")
    parser.add_argument("--build-qipedc-alphabet", action="store_true", help="Extract all 29 QIPEDC alphabet clips")
    args = parser.parse_args()

    if args.build_qipedc_alphabet:
        build_qipedc_alphabet_clips()
        return

    if not args.video:
        parser.error("Provide --video <path> or --build-qipedc-alphabet")

    clip = extract_clip_from_video(
        video_path=args.video,
        gloss=args.gloss,
        display_vi=args.display_vi,
        category="custom",
        target_fps=args.fps,
    )
    out_path = Path(args.out) if args.out else BASE_DIR / "motion_clips" / "custom" / f"{args.gloss}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(clip, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path} ({len(clip['frames'])} frames, {clip['duration']}s, hand_ratio={clip['hand_ratio']})")


if __name__ == "__main__":
    main()
