"""Automated verification suite for the isolated VSL 3D Avatar Test Sandbox."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from server import app
from vsl_text_to_gloss import translate_text_to_vsl

QIPEDC_SAMPLE_VIDEO = Path(r"D:\vscode\code\KLTN_1.2\data\imported_videos\alphabet_qipedc\D0489.mp4")


def check_vrm_model() -> None:
    vrm_path = BASE_DIR / "static" / "models" / "Seed-san.vrm"
    assert vrm_path.exists(), f"Missing {vrm_path}"
    size = vrm_path.stat().st_size
    assert size > 10_000_000, f"Seed-san.vrm too small: {size} bytes"
    magic = vrm_path.read_bytes()[:4]
    assert magic == b"glTF", f"Invalid VRM magic: {magic!r}"
    print(f"[PASS] VRM model verified: {vrm_path.name} ({size:,} bytes, magic={magic!r})")


def check_clip_files() -> None:
    expected = {
        "words": 20,
        "numbers": 9,
        "alphabet": 29,
    }
    total_checked = 0
    for cat, count in expected.items():
        cat_dir = BASE_DIR / "motion_clips" / cat
        files = sorted(cat_dir.glob("*.json"))
        assert len(files) == count, f"Expected {count} clips in {cat}, found {len(files)}"
        for fpath in files:
            data = json.loads(fpath.read_text(encoding="utf-8"))
            frames = data.get("frames", [])
            min_frames = 10 if cat == "alphabet" else 2
            assert len(frames) >= min_frames, f"{fpath.name}: only {len(frames)} frames"
            for fr in frames:
                for bname, q in fr.get("bones", {}).items():
                    assert len(q) == 4, f"{fpath.name} {bname}: expected len 4"
                    assert all(math.isfinite(float(x)) for x in q), f"{fpath.name} {bname}: non-finite quat"
                    norm = math.sqrt(sum(float(x) * float(x) for x in q))
                    assert abs(norm - 1.0) < 1e-3, f"{fpath.name} {bname}: non-unit quat norm={norm}"
            total_checked += 1
    print(f"[PASS] All {total_checked} motion clips verified (finite unit quaternions, valid frame counts)")


def check_translator() -> None:
    r1 = translate_text_to_vsl("Xin chào, tôi là người khiếm thính", mode="vsl")
    g1 = [t["gloss"] for t in r1["tokens"]]
    assert g1 == ["xin_chao", "toi", "diec"], f"Unexpected g1: {g1}"
    assert "SMILE" in r1["tokens"][0]["nmm"]

    r2 = translate_text_to_vsl("Tôi không muốn", mode="vsl")
    assert [t["gloss"] for t in r2["tokens"]] == ["toi", "khong_muon"]
    assert "SHAKE" in r2["tokens"][1]["nmm"]

    r3 = translate_text_to_vsl("Bạn cần giúp đỡ không?", mode="vsl")
    assert [t["gloss"] for t in r3["tokens"]] == ["ban", "giup_do", "can_khong"]
    assert "BROW_UP" in r3["tokens"][2]["nmm"]

    r4 = translate_text_to_vsl("Tên tôi là An", mode="vsl")
    g4 = [t["gloss"] for t in r4["tokens"]]
    assert "chu_a" in g4 and "chu_n" in g4, f"Expected fingerspelling chu_a, chu_n in {g4}"

    r5 = translate_text_to_vsl("Tôi thích gia đình", mode="vsl")
    assert [t["gloss"] for t in r5["tokens"]] == ["toi", "gia_dinh", "thich"], f"Unexpected SOV: {r5['tokens']}"
    print("[PASS] VSL text-to-gloss translator verified (VSL order, NMM tags, OOV fingerspelling)")


def check_api_endpoints() -> None:
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200 and "VSL 3D Avatar Lab" in r_idx.text

    r_vrm = client.get("/static/models/Seed-san.vrm")
    assert r_vrm.status_code == 200 and len(r_vrm.content) > 10_000_000

    r_cat = client.get("/api/catalog")
    assert r_cat.status_code == 200
    cat_data = r_cat.json()
    assert cat_data["total"] >= 58, f"Expected >=58 clips, got {cat_data['total']}"

    r_tr = client.post("/api/translate", json={"text": "Tên tôi là An", "mode": "vsl"})
    assert r_tr.status_code == 200
    toks = r_tr.json()["tokens"]
    assert all(t["has_clip"] for t in toks), f"Some tokens missing clip: {toks}"

    r_xc = client.get("/api/clip/by-gloss/xin_chao")
    assert r_xc.status_code == 200 and r_xc.json()["gloss"] == "xin_chao"

    r_ca = client.get("/api/clip/by-gloss/chu_a")
    assert r_ca.status_code == 200 and r_ca.json()["source"] == "mediapipe_holistic_video"

    # Save pose test + cleanup
    test_custom = BASE_DIR / "motion_clips" / "custom" / "unit_test_pose.json"
    try:
        r_save = client.post(
            "/api/save-pose",
            json={
                "gloss": "unit_test_pose",
                "display_vi": "Test Pose",
                "bones": {"rightUpperArm": [0.0, 0.0, 0.0, 1.0]},
                "expressions": {"happy": 0.5},
                "nmm": ["SMILE"],
            },
        )
        assert r_save.status_code == 200 and test_custom.exists()
    finally:
        if test_custom.exists():
            test_custom.unlink()

    # Video extraction test (save=false)
    assert QIPEDC_SAMPLE_VIDEO.exists(), f"Missing sample video {QIPEDC_SAMPLE_VIDEO}"
    with QIPEDC_SAMPLE_VIDEO.open("rb") as fh:
        r_vid = client.post(
            "/api/extract-video",
            files={"video": ("D0489.mp4", fh, "video/mp4")},
            data={"gloss": "test_d0489", "display_vi": "Test A", "save": "false"},
        )
    assert r_vid.status_code == 200, f"extract-video failed: {r_vid.text}"
    v_sum = r_vid.json()["summary"]
    assert v_sum["frame_count"] >= 10, f"Too few frames extracted: {v_sum}"
    print(f"[PASS] All FastAPI endpoints verified (catalog={cat_data['total']}, extract-video={v_sum})")


def main() -> None:
    check_vrm_model()
    check_clip_files()
    check_translator()
    check_api_endpoints()
    print("\nALL SANDBOX TESTS PASSED!")


if __name__ == "__main__":
    main()
