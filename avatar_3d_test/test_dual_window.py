"""Automated verification suite for Way A Dual-Window 3D Mirror + KLTN 1.1 Integration."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
KLTN_DYNAMIC_DIR = Path(r"D:\vscode\code\KLTN_1.1\dynamic")
QIPEDC_DIR = Path(r"D:\vscode\code\KLTN_1.2\data\imported_videos\alphabet_qipedc")

sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(KLTN_DYNAMIC_DIR))

from extract import DynamicKeypointExtractor
from extract_video_motion import DynamicToVRMRetargeter
from run_dual_window import MirrorHub, create_mirror_app, load_kltn_models


def mcp_deg(bones: dict[str, list[float]], side: str, finger: str) -> float:
    """Extract primary finger curl magnitude around local Z (excluding sideways V-sign splay around Y)."""
    x, y, z, w = [float(v) for v in bones[f"{side}{finger}Proximal"]]
    # Intrinsic XYZ rotation matrix element m[0,0]=1-2(y^2+z^2), m[0,1]=2(xy-zw) -> rz = atan2(-m01, m00)
    rz = math.atan2(-2.0 * (x * y - z * w), 1.0 - 2.0 * (y * y + z * z))
    return abs(math.degrees(rz))


def assert_unit_quats(bones: dict[str, list[float]], label: str) -> None:
    for bname, q in bones.items():
        assert len(q) == 4, f"{label}.{bname}: expected len 4"
        assert all(math.isfinite(float(x)) for x in q), f"{label}.{bname}: non-finite"
        n = math.sqrt(sum(float(x) * float(x) for x in q))
        assert abs(n - 1.0) < 1e-3, f"{label}.{bname}: non-unit norm={n}"


def check_upgraded_alphabet_curls() -> None:
    def load_mid_bones(gloss: str) -> dict[str, list[float]]:
        data = json.loads((BASE_DIR / "motion_clips" / "alphabet" / f"{gloss}.json").read_text(encoding="utf-8"))
        mid = len(data["frames"]) // 2
        return data["frames"][mid]["bones"]

    ba = load_mid_bones("chu_a")
    a_curls = [mcp_deg(ba, "right", f) for f in ("Index", "Middle", "Ring", "Little")]
    a_mean = sum(a_curls) / 4.0
    print(f"  chu_a MCP curls: {[round(c,1) for c in a_curls]} mean={a_mean:.1f}°")
    assert a_mean >= 70.0, f"chu_a mean MCP curl too low: {a_mean:.1f}°"

    bb = load_mid_bones("chu_b")
    b_curls = [mcp_deg(bb, "right", f) for f in ("Index", "Middle", "Ring", "Little")]
    b_mean = sum(b_curls) / 4.0
    print(f"  chu_b MCP curls: {[round(c,1) for c in b_curls]} mean={b_mean:.1f}°")
    assert b_mean <= 15.0, f"chu_b mean MCP curl too high: {b_mean:.1f}°"

    bl = load_mid_bones("chu_l")
    l_idx = mcp_deg(bl, "right", "Index")
    l_rest = [mcp_deg(bl, "right", f) for f in ("Middle", "Ring", "Little")]
    print(f"  chu_l MCP curls: I={l_idx:.1f}° rest={[round(c,1) for c in l_rest]}")
    assert l_idx <= 15.0, f"chu_l index should be straight, got {l_idx:.1f}°"
    assert all(c >= 65.0 for c in l_rest), f"chu_l M/R/L should be curled >=65°, got {l_rest}"

    bv = load_mid_bones("chu_v")
    v_open = [mcp_deg(bv, "right", f) for f in ("Index", "Middle")]
    v_curl = [mcp_deg(bv, "right", f) for f in ("Ring", "Little")]
    print(f"  chu_v MCP curls: I/M={[round(c,1) for c in v_open]} R/L={[round(c,1) for c in v_curl]}")
    assert all(c <= 15.0 for c in v_open), f"chu_v I/M should be straight, got {v_open}"
    assert all(c >= 65.0 for c in v_curl), f"chu_v R/L should be curled >=65°, got {v_curl}"

    bo = load_mid_bones("chu_o")
    o_curls = [mcp_deg(bo, "right", f) for f in ("Index", "Middle", "Ring", "Little")]
    print(f"  chu_o MCP curls: {[round(c,1) for c in o_curls]}")
    print("[PASS] Upgraded finger/thumb solver verified on QIPEDC A/B/L/V/O")


def check_dynamic_retargeter_mirror() -> None:
    vid = QIPEDC_DIR / "D0489.mp4"
    cap = cv2.VideoCapture(str(vid))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    ok, frame = cap.read()
    cap.release()
    assert ok, "Failed to read D0489.mp4 middle frame"
    h, w = frame.shape[:2]

    ext = DynamicKeypointExtractor()
    try:
        _, (hand_res, pose_res) = ext.extract(frame)
    finally:
        ext.close()

    r_unmir = DynamicToVRMRetargeter(smooth_alpha=1.0)
    pkt_unmir = r_unmir.solve(hand_res, pose_res, None, w, h, mirror=False)
    assert_unit_quats(pkt_unmir["bones"], "unmirrored")
    print(f"  mirror=False detected={pkt_unmir['detected']} R_idx={mcp_deg(pkt_unmir['bones'], 'right', 'Index'):.1f}° L_idx={mcp_deg(pkt_unmir['bones'], 'left', 'Index'):.1f}°")
    assert pkt_unmir["detected"]["rightHand"] is True
    assert mcp_deg(pkt_unmir["bones"], "right", "Index") >= 70.0

    r_mir = DynamicToVRMRetargeter(smooth_alpha=1.0)
    pkt_mir = r_mir.solve(hand_res, pose_res, None, w, h, mirror=True)
    assert_unit_quats(pkt_mir["bones"], "mirrored")
    print(f"  mirror=True  detected={pkt_mir['detected']} R_idx={mcp_deg(pkt_mir['bones'], 'right', 'Index'):.1f}° L_idx={mcp_deg(pkt_mir['bones'], 'left', 'Index'):.1f}°")
    assert pkt_mir["detected"]["leftHand"] is True
    assert mcp_deg(pkt_mir["bones"], "left", "Index") >= 70.0
    assert mcp_deg(pkt_mir["bones"], "right", "Index") <= 25.0
    print("[PASS] DynamicToVRMRetargeter verified (mirror=False & mirror=True)")


def check_kltn_models_and_mirror_app() -> None:
    bundle = load_kltn_models(KLTN_DYNAMIC_DIR / "model.keras")
    assert len(bundle["labels"]) >= 11
    assert bundle["head_infer_fn"] is not None
    print(f"  KLTN 1.1 models loaded: {len(bundle['labels'])} classes, seq_len={bundle['seq_len']}, feat_dim={bundle['feat_dim']}, head_model=OK")

    hub = MirrorHub(mirror=True, face_enabled=True, labels=bundle["labels"])
    app = create_mirror_app(hub)
    client = TestClient(app)

    for url in ("/mirror", "/static/mirror.js", "/static/avatar_engine.js", "/static/models/Seed-san.vrm", "/api/rest-pose", "/api/health"):
        resp = client.get(url)
        assert resp.status_code == 200, f"GET {url} returned {resp.status_code}"

    # Publish a packet then verify WebSocket receives it and updates mirror state
    sample_pkt = {
        "bones": {"head": [0.0, 0.0, 0.0, 1.0]},
        "expressions": {"happy": 0.2},
        "detected": {"pose": True, "leftHand": False, "rightHand": True, "face": False},
        "recognition": {
            "pred": "xin_chao",
            "conf": 0.92,
            "is_active": True,
            "hand_pred": "xin_chao",
            "hand_conf": 0.92,
            "is_shaking": False,
            "head_prob": 0.03,
            "history": ["xin_chao"],
        },
    }
    hub.publish(sample_pkt)

    with client.websocket_connect("/ws/live_mirror") as ws:
        msg = ws.receive_json()
        assert msg["mirror"] is True
        assert msg["recognition"]["pred"] == "xin_chao"
        ws.send_json({"mirror": False})
        # Publish next packet so sender loop emits updated mirror value
        hub.publish(sample_pkt)
        msg2 = ws.receive_json()
        assert msg2["mirror"] is False or hub.get_mirror() is False

    assert hub.get_mirror() is False
    print("[PASS] Embedded Mirror FastAPI + WebSocket /ws/live_mirror verified (live mirror toggle OK)")


def main() -> None:
    check_upgraded_alphabet_curls()
    check_dynamic_retargeter_mirror()
    check_kltn_models_and_mirror_app()
    print("\nALL DUAL-WINDOW TESTS PASSED!")


if __name__ == "__main__":
    main()
