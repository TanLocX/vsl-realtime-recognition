"""Hand-tuned procedural VRM 1.0 keyframe motion library for KLTN 1.1 vocabulary.

Strictly follows VRM 1.0 Normalized Bone right-handed coordinates:
  +Y = up, +Z = forward (toward viewer), +X = character's left, -X = character's right.
  Identity quaternion [0, 0, 0, 1] = T-pose with palms facing down (-Y), thumbs forward (+Z).

Key verified local Euler XYZ rotations (matching Three.js Quaternion.setFromEuler(rx, ry, rz, 'XYZ')):
  rightUpperArm : +Z lowers arm (+1.22 rad ~ relaxed side), +Y swings arm forward (+Z), -X rolls palm forward/thumb up
  rightLowerArm : +Y bends elbow forward (+Z) in [0, +2.35 rad]
  right*Finger* : +Z curls finger inward toward palm (-Y)
  leftUpperArm  : -Z lowers arm (-1.22 rad ~ relaxed side), -Y swings arm forward (+Z), +X rolls palm forward/thumb up
  leftLowerArm  : -Y bends elbow forward (+Z) in [-2.35, 0 rad]
  left*Finger*  : -Z curls finger inward toward palm (-Y)
  head          : +Y turns head left, -Y turns right; +X nods down; +Z tilts right ear down
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
WORDS_DIR = BASE_DIR / "motion_clips" / "words"
NUMBERS_DIR = BASE_DIR / "motion_clips" / "numbers"


def euler_xyz_to_quat(rx: float, ry: float, rz: float) -> list[float]:
    """Convert intrinsic XYZ Euler angles (radians) to normalized quaternion [x, y, z, w]."""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)

    x = sx * cy * cz + cx * sy * sz
    y = cx * sy * cz - sx * cy * sz
    z = cx * cy * sz + sx * sy * cz
    w = cx * cy * cz - sx * sy * sz

    norm = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    return [round(x / norm, 6), round(y / norm, 6), round(z / norm, 6), round(w / norm, 6)]


def make_handshape(side: str, shape: str) -> dict[str, list[float]]:
    """Return normalized VRM 1.0 quaternions for all 15 finger bones on 'left' or 'right'."""
    is_right = side == "right"
    prefix = "right" if is_right else "left"
    s = 1.0 if is_right else -1.0  # curl sign around local Z (+Z curls right, -Z curls left)

    # Default curl triples (proximal, intermediate, distal) in positive magnitude (radians)
    presets: dict[str, dict[str, tuple[float, float, float]]] = {
        "relaxed": {
            "Thumb": (0.18, 0.12, 0.10),
            "Index": (0.18, 0.22, 0.16),
            "Middle": (0.24, 0.28, 0.18),
            "Ring": (0.30, 0.34, 0.20),
            "Little": (0.34, 0.38, 0.22),
        },
        "open": {
            "Thumb": (0.04, 0.04, 0.02),
            "Index": (0.03, 0.03, 0.02),
            "Middle": (0.03, 0.03, 0.02),
            "Ring": (0.03, 0.03, 0.02),
            "Little": (0.04, 0.04, 0.02),
        },
        "flat": {
            "Thumb": (0.10, 0.08, 0.05),
            "Index": (0.02, 0.02, 0.01),
            "Middle": (0.02, 0.02, 0.01),
            "Ring": (0.02, 0.02, 0.01),
            "Little": (0.02, 0.02, 0.01),
        },
        "fist": {
            "Thumb": (0.55, 0.55, 0.45),
            "Index": (1.28, 1.45, 0.95),
            "Middle": (1.32, 1.48, 0.98),
            "Ring": (1.34, 1.48, 0.98),
            "Little": (1.35, 1.45, 0.95),
        },
        "point": {
            "Thumb": (0.48, 0.48, 0.35),
            "Index": (0.02, 0.02, 0.01),
            "Middle": (1.28, 1.42, 0.90),
            "Ring": (1.32, 1.45, 0.92),
            "Little": (1.34, 1.45, 0.92),
        },
        "thumbs_up": {
            "Thumb": (-0.08, -0.05, 0.0),
            "Index": (1.28, 1.42, 0.92),
            "Middle": (1.32, 1.45, 0.95),
            "Ring": (1.34, 1.45, 0.95),
            "Little": (1.34, 1.42, 0.92),
        },
        "claw": {
            "Thumb": (0.30, 0.35, 0.25),
            "Index": (0.65, 0.85, 0.65),
            "Middle": (0.68, 0.88, 0.68),
            "Ring": (0.70, 0.90, 0.68),
            "Little": (0.70, 0.90, 0.68),
        },
        "pinch": {
            "Thumb": (0.42, 0.42, 0.35),
            "Index": (0.68, 0.92, 0.72),
            "Middle": (0.18, 0.20, 0.14),
            "Ring": (0.15, 0.16, 0.12),
            "Little": (0.14, 0.15, 0.12),
        },
        "num_1": {
            "Thumb": (0.48, 0.48, 0.36),
            "Index": (0.02, 0.02, 0.01),
            "Middle": (1.32, 1.45, 0.92),
            "Ring": (1.34, 1.45, 0.92),
            "Little": (1.35, 1.45, 0.92),
        },
        "num_2": {
            "Thumb": (0.48, 0.50, 0.36),
            "Index": (0.02, 0.02, 0.01),
            "Middle": (0.02, 0.02, 0.01),
            "Ring": (1.32, 1.45, 0.92),
            "Little": (1.35, 1.45, 0.92),
        },
        "num_3": {
            "Thumb": (0.02, 0.02, 0.01),
            "Index": (0.02, 0.02, 0.01),
            "Middle": (0.02, 0.02, 0.01),
            "Ring": (1.32, 1.45, 0.92),
            "Little": (1.35, 1.45, 0.92),
        },
        "num_4": {
            "Thumb": (0.62, 0.65, 0.55),
            "Index": (0.02, 0.02, 0.01),
            "Middle": (0.02, 0.02, 0.01),
            "Ring": (0.02, 0.02, 0.01),
            "Little": (0.02, 0.02, 0.01),
        },
        "num_5": {
            "Thumb": (0.0, 0.0, 0.0),
            "Index": (0.02, 0.02, 0.01),
            "Middle": (0.02, 0.02, 0.01),
            "Ring": (0.02, 0.02, 0.01),
            "Little": (0.02, 0.02, 0.01),
        },
        "num_6": {
            "Thumb": (0.42, 0.45, 0.35),
            "Index": (0.02, 0.02, 0.01),
            "Middle": (0.02, 0.02, 0.01),
            "Ring": (0.02, 0.02, 0.01),
            "Little": (1.05, 1.15, 0.72),
        },
        "num_7": {
            "Thumb": (0.42, 0.45, 0.35),
            "Index": (0.02, 0.02, 0.01),
            "Middle": (0.02, 0.02, 0.01),
            "Ring": (1.05, 1.15, 0.72),
            "Little": (0.02, 0.02, 0.01),
        },
        "num_8": {
            "Thumb": (0.42, 0.45, 0.35),
            "Index": (0.02, 0.02, 0.01),
            "Middle": (1.05, 1.15, 0.72),
            "Ring": (0.02, 0.02, 0.01),
            "Little": (0.02, 0.02, 0.01),
        },
        "num_9": {
            "Thumb": (0.45, 0.45, 0.35),
            "Index": (0.98, 1.12, 0.72),
            "Middle": (0.02, 0.02, 0.01),
            "Ring": (0.02, 0.02, 0.01),
            "Little": (0.02, 0.02, 0.01),
        },
        "ok": {
            "Thumb": (0.40, 0.38, 0.25),
            "Index": (0.72, 0.95, 0.68),
            "Middle": (0.04, 0.05, 0.02),
            "Ring": (0.04, 0.05, 0.02),
            "Little": (0.04, 0.05, 0.02),
        },
    }

    spec = presets.get(shape, presets["relaxed"])
    bones: dict[str, list[float]] = {}

    for finger, (c1, c2, c3) in spec.items():
        if finger == "Thumb":
            # Right thumb curls inward across palm with (+rx, -ry) roughly
            bones[f"{prefix}ThumbMetacarpal"] = euler_xyz_to_quat(c1 * 0.45, -s * c1 * 0.55, s * c1 * 0.15)
            bones[f"{prefix}ThumbProximal"] = euler_xyz_to_quat(c2 * 0.55, -s * c2 * 0.28, s * c2 * 0.12)
            bones[f"{prefix}ThumbDistal"] = euler_xyz_to_quat(c3 * 0.60, -s * c3 * 0.20, 0.0)
        else:
            splay = 0.0
            if shape in {"open", "num_5", "num_4", "num_2", "num_3"}:
                if finger == "Index":
                    splay = -s * 0.12
                elif finger == "Middle":
                    splay = 0.0
                elif finger == "Ring":
                    splay = s * 0.08
                elif finger == "Little":
                    splay = s * 0.16
            bones[f"{prefix}{finger}Proximal"] = euler_xyz_to_quat(0.0, splay, s * c1)
            bones[f"{prefix}{finger}Intermediate"] = euler_xyz_to_quat(0.0, 0.0, s * c2)
            bones[f"{prefix}{finger}Distal"] = euler_xyz_to_quat(0.0, 0.0, s * c3)

    return bones


def pose(
    *,
    ru: tuple[float, float, float] = (0.05, 0.10, 1.24),
    rl: tuple[float, float, float] = (0.0, 0.24, 0.0),
    rh: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rhand: str = "relaxed",
    lu: tuple[float, float, float] = (0.05, -0.10, -1.24),
    ll: tuple[float, float, float] = (0.0, -0.24, 0.0),
    lh: tuple[float, float, float] = (0.0, 0.0, 0.0),
    lhand: str = "relaxed",
    spine: tuple[float, float, float] = (0.0, 0.0, 0.0),
    chest: tuple[float, float, float] = (0.0, 0.0, 0.0),
    neck: tuple[float, float, float] = (0.0, 0.0, 0.0),
    head: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, list[float]]:
    """Build a complete upper-body VRM 1.0 pose dict from compact Euler tuples."""
    bones: dict[str, list[float]] = {
        "spine": euler_xyz_to_quat(*spine),
        "chest": euler_xyz_to_quat(*chest),
        "neck": euler_xyz_to_quat(*neck),
        "head": euler_xyz_to_quat(*head),
        "rightShoulder": euler_xyz_to_quat(0.0, 0.0, 0.0),
        "leftShoulder": euler_xyz_to_quat(0.0, 0.0, 0.0),
        "rightUpperArm": euler_xyz_to_quat(*ru),
        "rightLowerArm": euler_xyz_to_quat(*rl),
        "rightHand": euler_xyz_to_quat(*rh),
        "leftUpperArm": euler_xyz_to_quat(*lu),
        "leftLowerArm": euler_xyz_to_quat(*ll),
        "leftHand": euler_xyz_to_quat(*lh),
    }
    bones.update(make_handshape("right", rhand))
    bones.update(make_handshape("left", lhand))
    return bones


REST_POSE = pose()


def make_clip(
    gloss: str,
    display_vi: str,
    category: str,
    duration: float,
    nmm: list[str],
    keyframes: list[tuple[float, dict[str, list[float]], dict[str, float]]],
    description_vi: str = "",
) -> dict[str, Any]:
    frames = []
    for t, bones, expr in keyframes:
        frames.append(
            {
                "t": round(t, 4),
                "bones": bones,
                "expressions": {k: round(v, 3) for k, v in expr.items()},
            }
        )
    return {
        "gloss": gloss,
        "display_vi": display_vi,
        "category": category,
        "source": "procedural_vrm1",
        "fps": 30,
        "duration": round(duration, 3),
        "nmm": nmm,
        "description_vi": description_vi,
        "frames": frames,
    }


def build_word_clips() -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []

    # 1. rest
    clips.append(
        make_clip(
            "rest",
            "Tư thế nghỉ",
            "words",
            1.0,
            [],
            [
                (0.0, pose(), {}),
                (0.5, pose(chest=(0.015, 0.0, 0.0), head=(0.01, 0.0, 0.0)), {}),
                (1.0, pose(), {}),
            ],
            "Tư thế đứng nghỉ tự nhiên trước và sau khi ký hiệu.",
        )
    )

    # 2. xin_chao — open right hand raised beside temple/head waving gently left-right
    clips.append(
        make_clip(
            "xin_chao",
            "Xin chào",
            "words",
            1.35,
            ["SMILE", "NOD"],
            [
                (0.0, pose(ru=(-0.25, 0.25, 0.85), rl=(0.0, 1.35, 0.0), rh=(-0.1, 0.0, 0.1), rhand="open"), {"happy": 0.35}),
                (0.32, pose(ru=(-1.15, 0.48, 0.48), rl=(0.0, 1.85, 0.0), rh=(0.0, 0.0, -0.25), rhand="open", head=(0.05, 0.04, 0.04)), {"happy": 0.7}),
                (0.58, pose(ru=(-1.15, 0.52, 0.44), rl=(0.0, 1.72, 0.0), rh=(0.0, 0.0, 0.22), rhand="open", head=(0.08, -0.04, -0.03)), {"happy": 0.75}),
                (0.84, pose(ru=(-1.15, 0.48, 0.48), rl=(0.0, 1.85, 0.0), rh=(0.0, 0.0, -0.22), rhand="open", head=(0.05, 0.04, 0.03)), {"happy": 0.72}),
                (1.10, pose(ru=(-1.15, 0.52, 0.44), rl=(0.0, 1.70, 0.0), rh=(0.0, 0.0, 0.18), rhand="open", head=(0.03, 0.0, 0.0)), {"happy": 0.60}),
                (1.35, pose(ru=(-0.35, 0.25, 0.90), rl=(0.0, 1.05, 0.0), rhand="open"), {"happy": 0.35}),
            ],
            "Tay phải xòe nâng ngang thái dương/vai và vẫy nhẹ kèm nụ cười.",
        )
    )

    # 3. cam_on — flat right hand touches chin/chest then extends forward with gentle nod
    clips.append(
        make_clip(
            "cam_on",
            "Cảm ơn",
            "words",
            1.25,
            ["SMILE", "NOD"],
            [
                (0.0, pose(ru=(-0.45, 0.45, 0.95), rl=(0.0, 1.20, 0.0), rhand="flat"), {"happy": 0.4}),
                (0.36, pose(ru=(-0.95, 0.85, 0.70), rl=(0.0, 1.95, 0.0), rh=(0.15, 0.15, -0.1), rhand="flat", head=(0.10, 0.0, 0.0)), {"happy": 0.72}),
                (0.76, pose(ru=(-0.55, 0.68, 0.92), rl=(0.0, 0.95, 0.0), rh=(0.25, 0.0, -0.12), rhand="open", chest=(0.04, 0.0, 0.0), head=(0.16, 0.0, 0.0)), {"happy": 0.78}),
                (1.05, pose(ru=(-0.55, 0.68, 0.94), rl=(0.0, 0.90, 0.0), rh=(0.25, 0.0, -0.12), rhand="open", head=(0.08, 0.0, 0.0)), {"happy": 0.65}),
                (1.25, pose(ru=(-0.35, 0.35, 1.08), rl=(0.0, 0.75, 0.0), rhand="relaxed"), {"happy": 0.3}),
            ],
            "Lòng bàn tay phải khép chạm nhẹ cằm/miệng rồi đưa ra trước, gật đầu nhẹ.",
        )
    )

    # 4. xin_loi — flat/fist right hand circles gently on chest with sad expression
    clips.append(
        make_clip(
            "xin_loi",
            "Xin lỗi",
            "words",
            1.40,
            ["SAD"],
            [
                (0.0, pose(ru=(-0.4, 0.55, 0.95), rl=(0.0, 1.45, 0.0), rhand="fist"), {"sad": 0.35}),
                (0.32, pose(ru=(-0.65, 0.85, 0.82), rl=(0.0, 2.02, 0.0), rhand="fist", head=(0.12, 0.0, 0.06)), {"sad": 0.65}),
                (0.62, pose(ru=(-0.72, 0.78, 0.70), rl=(0.0, 1.92, 0.0), rhand="fist", head=(0.15, -0.05, 0.08)), {"sad": 0.70}),
                (0.92, pose(ru=(-0.60, 0.92, 0.88), rl=(0.0, 2.06, 0.0), rhand="fist", head=(0.12, 0.03, 0.06)), {"sad": 0.68}),
                (1.18, pose(ru=(-0.65, 0.84, 0.80), rl=(0.0, 1.98, 0.0), rhand="fist", head=(0.08, 0.0, 0.04)), {"sad": 0.55}),
                (1.40, pose(ru=(-0.3, 0.35, 1.12), rl=(0.0, 0.85, 0.0), rhand="relaxed"), {"sad": 0.2}),
            ],
            "Tay phải nắm nhẹ xoay vòng trước ngực kèm ánh mắt/nét mặt hối lỗi.",
        )
    )

    # 5. toi — right index finger points cleanly inward to chest
    clips.append(
        make_clip(
            "toi",
            "Tôi",
            "words",
            0.95,
            [],
            [
                (0.0, pose(ru=(-0.35, 0.45, 1.0), rl=(0.0, 1.25, 0.0), rhand="point"), {}),
                (0.34, pose(ru=(-0.68, 0.92, 0.82), rl=(0.0, 2.15, 0.0), rh=(0.0, 0.35, 0.0), rhand="point"), {}),
                (0.70, pose(ru=(-0.68, 0.92, 0.82), rl=(0.0, 2.15, 0.0), rh=(0.0, 0.35, 0.0), rhand="point"), {}),
                (0.95, pose(ru=(-0.35, 0.40, 1.08), rl=(0.0, 1.10, 0.0), rhand="relaxed"), {}),
            ],
            "Ngón trỏ phải chỉ thẳng vào giữa ngực bản thân.",
        )
    )

    # 6. ban — right index finger points forward toward viewer
    clips.append(
        make_clip(
            "ban",
            "Bạn",
            "words",
            0.95,
            [],
            [
                (0.0, pose(ru=(-0.25, 0.55, 1.02), rl=(0.0, 1.20, 0.0), rhand="point"), {}),
                (0.32, pose(ru=(-0.70, 0.95, 0.88), rl=(0.0, 0.72, 0.0), rh=(-0.15, -0.30, 0.0), rhand="point"), {}),
                (0.70, pose(ru=(-0.70, 0.95, 0.88), rl=(0.0, 0.72, 0.0), rh=(-0.15, -0.30, 0.0), rhand="point"), {}),
                (0.95, pose(ru=(-0.30, 0.40, 1.10), rl=(0.0, 0.85, 0.0), rhand="relaxed"), {}),
            ],
            "Ngón trỏ phải chỉ hướng thẳng ra trước (người đối diện).",
        )
    )

    # 7. co — right thumbs-up / affirmative drop + nod
    clips.append(
        make_clip(
            "co",
            "Có",
            "words",
            1.00,
            ["NOD"],
            [
                (0.0, pose(ru=(-0.5, 0.55, 0.82), rl=(0.0, 1.45, 0.0), rhand="thumbs_up"), {}),
                (0.28, pose(ru=(-0.85, 0.72, 0.65), rl=(0.0, 1.68, 0.0), rh=(0.0, 0.0, -0.2), rhand="thumbs_up", head=(-0.05, 0.0, 0.0)), {"happy": 0.25}),
                (0.55, pose(ru=(-0.75, 0.72, 0.85), rl=(0.0, 1.48, 0.0), rh=(0.0, 0.0, 0.25), rhand="thumbs_up", head=(0.18, 0.0, 0.0)), {"happy": 0.30}),
                (0.80, pose(ru=(-0.82, 0.72, 0.72), rl=(0.0, 1.60, 0.0), rh=(0.0, 0.0, -0.05), rhand="thumbs_up", head=(0.02, 0.0, 0.0)), {"happy": 0.25}),
                (1.00, pose(ru=(-0.40, 0.38, 1.05), rl=(0.0, 0.90, 0.0), rhand="relaxed"), {}),
            ],
            "Tay phải nắm ngón cái dựng lên (thumbs-up) nhấn nhẹ kèm gật đầu.",
        )
    )

    # 8. khong — raised open/flat hand waving side-to-side + head shake
    clips.append(
        make_clip(
            "khong",
            "Không",
            "words",
            1.15,
            ["SHAKE"],
            [
                (0.0, pose(ru=(-0.75, 0.55, 0.68), rl=(0.0, 1.55, 0.0), rhand="open"), {"angry": 0.15}),
                (0.25, pose(ru=(-1.10, 0.62, 0.58), rl=(0.0, 1.62, 0.0), rh=(0.0, 0.0, -0.25), rhand="open", head=(0.0, 0.26, 0.0)), {"angry": 0.22}),
                (0.52, pose(ru=(-1.10, 0.58, 0.62), rl=(0.0, 1.52, 0.0), rh=(0.0, 0.0, 0.25), rhand="open", head=(0.0, -0.26, 0.0)), {"angry": 0.24}),
                (0.78, pose(ru=(-1.10, 0.62, 0.58), rl=(0.0, 1.62, 0.0), rh=(0.0, 0.0, -0.25), rhand="open", head=(0.0, 0.22, 0.0)), {"angry": 0.22}),
                (1.00, pose(ru=(-1.02, 0.58, 0.64), rl=(0.0, 1.50, 0.0), rhand="open", head=(0.0, -0.10, 0.0)), {"angry": 0.15}),
                (1.15, pose(ru=(-0.45, 0.35, 1.02), rl=(0.0, 0.90, 0.0), rhand="relaxed"), {}),
            ],
            "Tay phải lắc ngang trước ngực đồng bộ động tác lắc đầu phủ định [SHAKE].",
        )
    )

    # 9. muon — both claw hands pull inward gently toward chest
    clips.append(
        make_clip(
            "muon",
            "Muốn",
            "words",
            1.15,
            [],
            [
                (0.0, pose(ru=(-0.55, 0.68, 0.92), rl=(0.0, 1.05, 0.0), rhand="claw", lu=(-0.55, -0.68, -0.92), ll=(0.0, -1.05, 0.0), lhand="claw"), {}),
                (0.35, pose(ru=(-0.62, 0.85, 0.78), rl=(0.0, 1.25, 0.0), rh=(0.25, 0.0, 0.0), rhand="claw", lu=(-0.62, -0.85, -0.78), ll=(0.0, -1.25, 0.0), lh=(0.25, 0.0, 0.0), lhand="claw"), {}),
                (0.76, pose(ru=(-0.45, 0.78, 0.98), rl=(0.0, 1.88, 0.0), rh=(0.28, 0.0, 0.0), rhand="claw", lu=(-0.45, -0.78, -0.98), ll=(0.0, -1.88, 0.0), lh=(0.28, 0.0, 0.0), lhand="claw"), {"happy": 0.15}),
                (1.15, pose(ru=(-0.25, 0.40, 1.12), rl=(0.0, 0.85, 0.0), rhand="relaxed", lu=(-0.25, -0.40, -1.12), ll=(0.0, -0.85, 0.0), lhand="relaxed"), {}),
            ],
            "Hai bàn tay khum nhẹ kéo từ phía trước về phía ngực thể hiện mong muốn.",
        )
    )

    # 10. khong_muon — exact same hand shape as 'muon' paired with head SHAKE (KLTN 1.1 signature negation!)
    clips.append(
        make_clip(
            "khong_muon",
            "Không muốn",
            "words",
            1.30,
            ["SHAKE"],
            [
                (0.0, pose(ru=(-0.55, 0.68, 0.92), rl=(0.0, 1.05, 0.0), rhand="claw", lu=(-0.55, -0.68, -0.92), ll=(0.0, -1.05, 0.0), lhand="claw"), {"angry": 0.2}),
                (0.32, pose(ru=(-0.62, 0.85, 0.78), rl=(0.0, 1.28, 0.0), rh=(0.25, 0.0, 0.0), rhand="claw", lu=(-0.62, -0.85, -0.78), ll=(0.0, -1.28, 0.0), lh=(0.25, 0.0, 0.0), lhand="claw", head=(0.0, 0.27, 0.0)), {"angry": 0.30}),
                (0.60, pose(ru=(-0.48, 0.80, 0.94), rl=(0.0, 1.82, 0.0), rh=(0.28, 0.0, 0.0), rhand="claw", lu=(-0.48, -0.80, -0.94), ll=(0.0, -1.82, 0.0), lh=(0.28, 0.0, 0.0), lhand="claw", head=(0.0, -0.27, 0.0)), {"angry": 0.32}),
                (0.88, pose(ru=(-0.46, 0.78, 0.96), rl=(0.0, 1.85, 0.0), rh=(0.28, 0.0, 0.0), rhand="claw", lu=(-0.46, -0.78, -0.96), ll=(0.0, -1.85, 0.0), lh=(0.28, 0.0, 0.0), lhand="claw", head=(0.0, 0.24, 0.0)), {"angry": 0.28}),
                (1.12, pose(ru=(-0.46, 0.78, 0.96), rl=(0.0, 1.80, 0.0), rh=(0.28, 0.0, 0.0), rhand="claw", lu=(-0.46, -0.78, -0.96), ll=(0.0, -1.80, 0.0), lh=(0.28, 0.0, 0.0), lhand="claw", head=(0.0, -0.14, 0.0)), {"angry": 0.20}),
                (1.30, pose(ru=(-0.25, 0.40, 1.12), rl=(0.0, 0.85, 0.0), rhand="relaxed", lu=(-0.25, -0.40, -1.12), ll=(0.0, -0.85, 0.0), lhand="relaxed"), {}),
            ],
            "Giữ nguyên dáng tay 'muốn' nhưng kết hợp lắc đầu phủ định [SHAKE] — minh họa trực tiếp điểm nhấn KLTN 1.1.",
        )
    )

    # 11. thich — thumb/index pinch/flat pull outward gently from chest with smile
    clips.append(
        make_clip(
            "thich",
            "Thích",
            "words",
            1.15,
            ["SMILE"],
            [
                (0.0, pose(ru=(-0.45, 0.55, 0.92), rl=(0.0, 1.55, 0.0), rhand="flat"), {"happy": 0.45}),
                (0.32, pose(ru=(-0.70, 0.86, 0.80), rl=(0.0, 2.08, 0.0), rhand="open", head=(0.02, 0.0, 0.05)), {"happy": 0.72}),
                (0.68, pose(ru=(-0.62, 0.80, 0.88), rl=(0.0, 1.42, 0.0), rhand="pinch", head=(0.06, 0.0, 0.02)), {"happy": 0.78}),
                (0.95, pose(ru=(-0.62, 0.80, 0.88), rl=(0.0, 1.42, 0.0), rhand="pinch"), {"happy": 0.65}),
                (1.15, pose(ru=(-0.35, 0.35, 1.08), rl=(0.0, 0.85, 0.0), rhand="relaxed"), {"happy": 0.3}),
            ],
            "Tay phải đặt trước ngực rồi khép nhẹ ngón tay kéo ra ngoài kèm nụ cười.",
        )
    )

    # 12. hieu — right index snaps up near temple + clear affirmative nod
    clips.append(
        make_clip(
            "hieu",
            "Hiểu",
            "words",
            1.05,
            ["NOD"],
            [
                (0.0, pose(ru=(-0.6, 0.35, 0.75), rl=(0.0, 1.55, 0.0), rhand="fist"), {}),
                (0.30, pose(ru=(-0.95, 0.56, 0.42), rl=(0.0, 1.98, 0.0), rhand="fist", head=(-0.03, 0.0, 0.0)), {"happy": 0.25}),
                (0.55, pose(ru=(-0.98, 0.56, 0.38), rl=(0.0, 1.92, 0.0), rhand="point", head=(0.18, 0.0, 0.0)), {"happy": 0.40}),
                (0.82, pose(ru=(-0.95, 0.56, 0.42), rl=(0.0, 1.92, 0.0), rhand="point", head=(0.04, 0.0, 0.0)), {"happy": 0.30}),
                (1.05, pose(ru=(-0.42, 0.28, 1.02), rl=(0.0, 0.90, 0.0), rhand="relaxed"), {}),
            ],
            "Tay phải gần thái dương bật ngón trỏ lên kèm động tác gật đầu.",
        )
    )

    # 13. khong_hieu — right index/hand at temple with brow furrow + head shake
    clips.append(
        make_clip(
            "khong_hieu",
            "Không hiểu",
            "words",
            1.30,
            ["SHAKE", "BROW_DOWN"],
            [
                (0.0, pose(ru=(-0.65, 0.40, 0.72), rl=(0.0, 1.65, 0.0), rhand="point"), {"angry": 0.3}),
                (0.28, pose(ru=(-0.94, 0.58, 0.45), rl=(0.0, 1.96, 0.0), rhand="point", head=(0.0, 0.26, 0.05)), {"angry": 0.52}),
                (0.56, pose(ru=(-0.96, 0.56, 0.40), rl=(0.0, 1.86, 0.0), rhand="claw", head=(0.0, -0.26, -0.05)), {"angry": 0.55}),
                (0.84, pose(ru=(-0.94, 0.58, 0.45), rl=(0.0, 1.96, 0.0), rhand="point", head=(0.0, 0.24, 0.04)), {"angry": 0.50}),
                (1.10, pose(ru=(-0.94, 0.56, 0.45), rl=(0.0, 1.86, 0.0), rhand="claw", head=(0.0, -0.14, 0.0)), {"angry": 0.40}),
                (1.30, pose(ru=(-0.45, 0.30, 1.02), rl=(0.0, 0.90, 0.0), rhand="relaxed"), {}),
            ],
            "Ký hiệu tay gần thái dương bắt buộc kèm nhíu mày [BROW_DOWN] và lắc đầu [SHAKE].",
        )
    )

    # 14. diec — index finger touches ear then mouth/chin area
    clips.append(
        make_clip(
            "diec",
            "Điếc / Khiếm thính",
            "words",
            1.25,
            [],
            [
                (0.0, pose(ru=(-0.55, 0.35, 0.78), rl=(0.0, 1.50, 0.0), rhand="point"), {}),
                (0.34, pose(ru=(-0.96, 0.44, 0.48), rl=(0.0, 2.00, 0.0), rhand="point", head=(0.0, -0.08, 0.04)), {}),
                (0.62, pose(ru=(-0.90, 0.62, 0.56), rl=(0.0, 1.95, 0.0), rhand="point", head=(0.02, 0.0, 0.0)), {}),
                (0.92, pose(ru=(-0.82, 0.78, 0.68), rl=(0.0, 2.00, 0.0), rhand="point", head=(0.05, 0.0, 0.0)), {}),
                (1.25, pose(ru=(-0.38, 0.30, 1.08), rl=(0.0, 0.90, 0.0), rhand="relaxed"), {}),
            ],
            "Ngón trỏ phải chạm vùng tai rồi di chuyển xuống gần khóe miệng/cằm.",
        )
    )

    # 15. gia_dinh — both hands trace an arc together in front of chest forming a circle
    clips.append(
        make_clip(
            "gia_dinh",
            "Gia đình",
            "words",
            1.40,
            ["SMILE"],
            [
                (0.0, pose(ru=(-0.35, 0.55, 0.96), rl=(0.0, 1.15, 0.0), rhand="ok", lu=(-0.35, -0.55, -0.96), ll=(0.0, -1.15, 0.0), lhand="ok"), {"happy": 0.25}),
                (0.35, pose(ru=(-0.58, 0.92, 0.88), rl=(0.0, 1.38, 0.0), rhand="ok", lu=(-0.58, -0.92, -0.88), ll=(0.0, -1.38, 0.0), lhand="ok"), {"happy": 0.45}),
                (0.75, pose(ru=(-0.62, 0.55, 0.78), rl=(0.0, 1.05, 0.0), rhand="ok", lu=(-0.62, -0.55, -0.78), ll=(0.0, -1.05, 0.0), lhand="ok"), {"happy": 0.50}),
                (1.12, pose(ru=(-0.58, 0.88, 0.90), rl=(0.0, 1.45, 0.0), rhand="ok", lu=(-0.58, -0.88, -0.90), ll=(0.0, -1.45, 0.0), lhand="ok"), {"happy": 0.45}),
                (1.40, pose(ru=(-0.28, 0.35, 1.12), rl=(0.0, 0.80, 0.0), rhand="relaxed", lu=(-0.28, -0.35, -1.12), ll=(0.0, -0.80, 0.0), lhand="relaxed"), {"happy": 0.2}),
            ],
            "Hai tay tạo dáng vòng tròn phía trước mở sang hai bên rồi khép lại tượng trưng gia đình.",
        )
    )

    # 16. giup_do — right fist supported by left flat palm lifting gently upward together
    clips.append(
        make_clip(
            "giup_do",
            "Giúp đỡ",
            "words",
            1.25,
            [],
            [
                (0.0, pose(ru=(-0.35, 0.65, 1.02), rl=(0.0, 1.40, 0.0), rhand="thumbs_up", lu=(-0.30, -0.65, -1.04), ll=(0.0, -1.30, 0.0), lhand="flat"), {}),
                (0.36, pose(ru=(-0.45, 0.88, 0.92), rl=(0.0, 1.55, 0.0), rhand="thumbs_up", lu=(-0.38, -0.88, -1.00), ll=(0.0, -1.45, 0.0), lh=(-0.15, 0.0, 0.0), lhand="flat"), {}),
                (0.78, pose(ru=(-0.78, 0.88, 0.72), rl=(0.0, 1.42, 0.0), rhand="thumbs_up", lu=(-0.70, -0.88, -0.80), ll=(0.0, -1.32, 0.0), lh=(-0.15, 0.0, 0.0), lhand="flat"), {"happy": 0.25}),
                (1.05, pose(ru=(-0.72, 0.86, 0.76), rl=(0.0, 1.40, 0.0), rhand="thumbs_up", lu=(-0.65, -0.86, -0.84), ll=(0.0, -1.30, 0.0), lhand="flat"), {"happy": 0.20}),
                (1.25, pose(ru=(-0.28, 0.40, 1.12), rl=(0.0, 0.85, 0.0), rhand="relaxed", lu=(-0.28, -0.40, -1.12), ll=(0.0, -0.85, 0.0), lhand="relaxed"), {}),
            ],
            "Lòng bàn tay trái đỡ nắm tay phải nâng cùng lên phía trước.",
        )
    )

    # 17. can_khong — two-beat question gesture with raised eyebrows [BROW_UP]
    clips.append(
        make_clip(
            "can_khong",
            "Cần không?",
            "words",
            1.35,
            ["BROW_UP"],
            [
                (0.0, pose(ru=(-0.45, 0.65, 0.94), rl=(0.0, 1.40, 0.0), rhand="flat", lu=(-0.38, -0.65, -1.00), ll=(0.0, -1.45, 0.0), lhand="flat"), {"surprised": 0.35}),
                (0.32, pose(ru=(-0.58, 0.86, 0.80), rl=(0.0, 1.55, 0.0), rh=(0.0, 0.0, 0.22), rhand="flat", lu=(-0.42, -0.86, -0.96), ll=(0.0, -1.60, 0.0), lhand="flat", head=(0.05, 0.0, 0.04)), {"surprised": 0.55}),
                (0.60, pose(ru=(-0.72, 0.80, 0.72), rl=(0.0, 1.48, 0.0), rh=(0.0, 0.0, -0.18), rhand="flat", lu=(-0.42, -0.86, -0.96), ll=(0.0, -1.60, 0.0), lhand="flat", head=(0.08, 0.0, -0.02)), {"surprised": 0.65}),
                (0.95, pose(ru=(-0.75, 0.72, 0.76), rl=(0.0, 1.38, 0.0), rh=(0.15, 0.0, 0.12), rhand="open", lu=(-0.42, -0.70, -0.96), ll=(0.0, -1.35, 0.0), lhand="open", head=(0.12, 0.0, 0.05)), {"surprised": 0.70}),
                (1.35, pose(ru=(-0.28, 0.40, 1.12), rl=(0.0, 0.85, 0.0), rhand="relaxed", lu=(-0.28, -0.40, -1.12), ll=(0.0, -0.85, 0.0), lhand="relaxed"), {"surprised": 0.15}),
            ],
            "Tay phải chặt nhẹ lên bàn tay trái rồi mở nghi vấn kèm nhướng mày [BROW_UP].",
        )
    )

    # 18. cha — open right thumb/hand taps gently near forehead
    clips.append(
        make_clip(
            "cha",
            "Cha",
            "words",
            1.05,
            [],
            [
                (0.0, pose(ru=(-0.72, 0.42, 0.66), rl=(0.0, 1.65, 0.0), rhand="open"), {}),
                (0.35, pose(ru=(-1.02, 0.68, 0.40), rl=(0.0, 1.95, 0.0), rhand="open"), {"happy": 0.15}),
                (0.68, pose(ru=(-0.98, 0.68, 0.44), rl=(0.0, 1.88, 0.0), rhand="open"), {"happy": 0.15}),
                (1.05, pose(ru=(-0.42, 0.30, 1.04), rl=(0.0, 0.90, 0.0), rhand="relaxed"), {}),
            ],
            "Bàn tay phải xòe đưa ngón cái chạm nhẹ vùng trán.",
        )
    )

    # 19. me_ma — open right thumb/hand taps gently near chin
    clips.append(
        make_clip(
            "me_ma",
            "Mẹ / Má",
            "words",
            1.05,
            [],
            [
                (0.0, pose(ru=(-0.52, 0.52, 0.88), rl=(0.0, 1.50, 0.0), rhand="open"), {}),
                (0.35, pose(ru=(-0.98, 0.78, 0.62), rl=(0.0, 2.08, 0.0), rhand="open"), {"happy": 0.25}),
                (0.68, pose(ru=(-0.94, 0.78, 0.66), rl=(0.0, 1.98, 0.0), rhand="open"), {"happy": 0.25}),
                (1.05, pose(ru=(-0.35, 0.35, 1.08), rl=(0.0, 0.85, 0.0), rhand="relaxed"), {}),
            ],
            "Bàn tay phải xòe đưa ngón cái chạm nhẹ vùng cằm.",
        )
    )

    # 20. nha — both flat hands meet above forming a peaked roof then slope outward
    clips.append(
        make_clip(
            "nha",
            "Nhà",
            "words",
            1.25,
            [],
            [
                (0.0, pose(ru=(-0.55, 0.72, 0.88), rl=(0.0, 1.40, 0.0), rhand="flat", lu=(-0.55, -0.72, -0.88), ll=(0.0, -1.40, 0.0), lhand="flat"), {}),
                (0.36, pose(ru=(-0.92, 0.88, 0.58), rl=(0.0, 1.62, 0.0), rh=(0.0, 0.0, 0.38), rhand="flat", lu=(-0.92, -0.88, -0.58), ll=(0.0, -1.62, 0.0), lh=(0.0, 0.0, -0.38), lhand="flat"), {}),
                (0.76, pose(ru=(-0.62, 0.70, 0.82), rl=(0.0, 1.15, 0.0), rh=(0.0, 0.0, 0.0), rhand="flat", lu=(-0.62, -0.70, -0.82), ll=(0.0, -1.15, 0.0), lh=(0.0, 0.0, 0.0), lhand="flat"), {}),
                (1.05, pose(ru=(-0.52, 0.70, 0.90), rl=(0.0, 1.05, 0.0), rhand="flat", lu=(-0.52, -0.70, -0.90), ll=(0.0, -1.05, 0.0), lhand="flat"), {}),
                (1.25, pose(ru=(-0.28, 0.38, 1.12), rl=(0.0, 0.80, 0.0), rhand="relaxed", lu=(-0.28, -0.38, -1.12), ll=(0.0, -0.80, 0.0), lhand="relaxed"), {}),
            ],
            "Hai bàn tay khép chạm nhau tạo mái nhà rồi trượt chéo xuống mô phỏng hai bức tường.",
        )
    )

    return clips


def build_number_clips() -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []
    for n in range(1, 10):
        shape = f"num_{n}"
        hold_pose = pose(
            ru=(-0.95, 0.56, 0.58),
            rl=(0.0, 1.65, 0.0),
            rh=(-0.15, 0.0, 0.0),
            rhand=shape,
        )
        entry_pose = pose(
            ru=(-0.52, 0.44, 0.92),
            rl=(0.0, 1.25, 0.0),
            rhand=shape,
        )
        clips.append(
            make_clip(
                f"so_{n}",
                f"Số {n}",
                "numbers",
                0.95,
                [],
                [
                    (0.0, entry_pose, {}),
                    (0.28, hold_pose, {}),
                    (0.72, hold_pose, {}),
                    (0.95, entry_pose, {}),
                ],
                f"Dáng bàn tay biểu diễn chữ số {n} trước ngực.",
            )
        )
    return clips


def save_clips(clips: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for clip in clips:
        out_path = out_dir / f"{clip['gloss']}.json"
        out_path.write_text(json.dumps(clip, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    words = build_word_clips()
    numbers = build_number_clips()
    save_clips(words, WORDS_DIR)
    save_clips(numbers, NUMBERS_DIR)
    print(f"Generated {len(words)} word clips -> {WORDS_DIR}")
    print(f"Generated {len(numbers)} number clips -> {NUMBERS_DIR}")
    print(f"Total procedural clips: {len(words) + len(numbers)}")


if __name__ == "__main__":
    main()
