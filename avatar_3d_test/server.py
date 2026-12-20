"""FastAPI Backend Server for the Isolated 3D Sign Language Avatar Test Sandbox.

Serves the interactive Three.js + VRM 1.0 studio UI, catalog/clip APIs, Vietnamese->VSL gloss
translator, MediaPipe Holistic video extraction, custom pose saving, and live webcam WebSocket.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from extract_video_motion import HolisticVRMRetargeter, extract_clip_from_video
from vsl_text_to_gloss import translate_text_to_vsl

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
CLIPS_ROOT = BASE_DIR / "motion_clips"
CATEGORIES = ("custom", "words", "numbers", "alphabet")

app = FastAPI(title="VSL 3D Avatar Test Sandbox (vivo-style Pipeline)", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _safe_slug(raw: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", raw.strip().lower()).strip("_")
    return slug[:48] or "custom_sign"


def _scan_catalog() -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    all_glosses: dict[str, str] = {}

    for cat in CATEGORIES:
        cat_dir = CLIPS_ROOT / cat
        if not cat_dir.exists():
            continue
        for fpath in sorted(cat_dir.glob("*.json")):
            try:
                data = json.loads(fpath.read_text(encoding="utf-8"))
            except Exception:
                continue
            gloss = str(data.get("gloss") or fpath.stem)
            meta = {
                "gloss": gloss,
                "display_vi": data.get("display_vi", gloss),
                "category": cat,
                "source": data.get("source", "unknown"),
                "source_video": data.get("source_video"),
                "duration": data.get("duration", 1.0),
                "fps": data.get("fps", 30),
                "frame_count": len(data.get("frames", [])),
                "nmm": data.get("nmm", []),
                "hand_ratio": data.get("hand_ratio"),
                "description_vi": data.get("description_vi", ""),
            }
            by_category[cat].append(meta)
            # Search priority matches CATEGORIES order (custom > words > numbers > alphabet)
            if gloss not in all_glosses:
                all_glosses[gloss] = cat

    total = sum(len(v) for v in by_category.values())
    return {
        "total": total,
        "categories": by_category,
        "gloss_map": all_glosses,
    }


def _find_clip_path(gloss: str, category: str | None = None) -> tuple[Path, str] | None:
    safe_g = _safe_slug(gloss)
    if category:
        if category not in CATEGORIES:
            return None
        p = CLIPS_ROOT / category / f"{safe_g}.json"
        if p.exists():
            return p, category
        return None
    for cat in CATEGORIES:
        p = CLIPS_ROOT / cat / f"{safe_g}.json"
        if p.exists():
            return p, cat
    return None


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html missing")
    return FileResponse(str(index_path))


@app.get("/api/catalog")
def get_catalog() -> JSONResponse:
    return JSONResponse(_scan_catalog())


@app.get("/api/clip/by-gloss/{gloss}")
def get_clip_by_gloss(gloss: str) -> JSONResponse:
    found = _find_clip_path(gloss)
    if found is None:
        raise HTTPException(status_code=404, detail=f"Clip not found for gloss: {gloss}")
    path, cat = found
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("category", cat)
    return JSONResponse(data)


@app.get("/api/clip/{category}/{gloss}")
def get_clip_by_category(category: str, gloss: str) -> JSONResponse:
    found = _find_clip_path(gloss, category=category)
    if found is None:
        raise HTTPException(status_code=404, detail=f"Clip not found: {category}/{gloss}")
    path, _ = found
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


class TranslateRequest(BaseModel):
    text: str
    mode: str = "vsl"


@app.post("/api/translate")
def translate_endpoint(req: TranslateRequest) -> JSONResponse:
    catalog = _scan_catalog()
    gloss_map: dict[str, str] = catalog["gloss_map"]
    result = translate_text_to_vsl(
        text=req.text,
        mode=req.mode,
        available_glosses=set(gloss_map.keys()),
    )
    for tok in result["tokens"]:
        g = tok["gloss"]
        tok["has_clip"] = g in gloss_map
        tok["category"] = gloss_map.get(g)
    return JSONResponse(result)


@app.post("/api/extract-video")
async def extract_video_endpoint(
    video: UploadFile = File(...),
    gloss: str = Form("custom_sign"),
    display_vi: str = Form(""),
    save: bool = Form(True),
) -> JSONResponse:
    safe_g = _safe_slug(gloss)
    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
    tmp_path: Path | None = None
    try:
        content = await video.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty video file")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        clip = extract_clip_from_video(
            video_path=tmp_path,
            gloss=safe_g,
            display_vi=(display_vi.strip() or safe_g),
            category="custom",
            target_fps=20.0,
        )
        saved_path: str | None = None
        if save:
            out_dir = CLIPS_ROOT / "custom"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{safe_g}.json"
            out_file.write_text(json.dumps(clip, ensure_ascii=False), encoding="utf-8")
            saved_path = str(out_file)

        return JSONResponse(
            {
                "ok": True,
                "saved": bool(save),
                "saved_path": saved_path,
                "summary": {
                    "gloss": clip["gloss"],
                    "display_vi": clip["display_vi"],
                    "frame_count": len(clip["frames"]),
                    "duration": clip["duration"],
                    "hand_ratio": clip.get("hand_ratio", 0.0),
                    "fps": clip.get("fps", 20.0),
                },
                "clip": clip,
            }
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video extraction failed: {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


class SavePoseRequest(BaseModel):
    gloss: str
    display_vi: str = ""
    bones: dict[str, list[float]]
    expressions: dict[str, float] = {}
    nmm: list[str] = []


@app.post("/api/save-pose")
def save_pose_endpoint(req: SavePoseRequest) -> JSONResponse:
    safe_g = _safe_slug(req.gloss)
    if not req.bones:
        raise HTTPException(status_code=400, detail="bones dict is empty")

    # Normalize every quaternion to unit length defensively
    norm_bones: dict[str, list[float]] = {}
    for bname, q in req.bones.items():
        if len(q) != 4:
            continue
        arr = np.asarray(q, dtype=np.float64)
        n = float(np.linalg.norm(arr))
        if not np.isfinite(n) or n < 1e-6:
            arr = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            arr = arr / n
        norm_bones[bname] = [round(float(v), 6) for v in arr]

    clean_expr = {k: round(float(max(0.0, min(1.0, v))), 3) for k, v in req.expressions.items()}
    clip = {
        "gloss": safe_g,
        "display_vi": (req.display_vi.strip() or safe_g),
        "category": "custom",
        "source": "bone_inspector_pose",
        "fps": 30,
        "duration": 1.1,
        "nmm": list(req.nmm),
        "description_vi": "Dáng tay tạo và lưu trực tiếp từ Tab Khớp 3D & NMM Inspector.",
        "frames": [
            {"t": 0.0, "bones": norm_bones, "expressions": clean_expr},
            {"t": 0.55, "bones": norm_bones, "expressions": clean_expr},
            {"t": 1.1, "bones": norm_bones, "expressions": clean_expr},
        ],
    }

    out_dir = CLIPS_ROOT / "custom"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{safe_g}.json"
    out_path.write_text(json.dumps(clip, ensure_ascii=False, indent=2), encoding="utf-8")
    return JSONResponse({"ok": True, "gloss": safe_g, "category": "custom", "saved_path": str(out_path), "clip": clip})


@app.websocket("/ws/webcam")
async def websocket_webcam(ws: WebSocket) -> None:
    await ws.accept()
    retargeter = HolisticVRMRetargeter(model_complexity=0, smooth_alpha=0.45, min_det=0.45, min_track=0.4)
    try:
        while True:
            payload = await ws.receive_json()
            img_data = str(payload.get("image", ""))
            mirror = bool(payload.get("mirror", True))
            if not img_data:
                continue
            if "," in img_data:
                img_data = img_data.split(",", 1)[1]
            raw_bytes = base64.b64decode(img_data)
            np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            if mirror:
                # Mirror horizontally so moving your right hand moves the avatar's mirrored/matching side
                frame = cv2.flip(frame, 1)
            result = retargeter.process_frame(frame, apply_ema=True)
            await ws.send_json(result)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        retargeter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VSL 3D Avatar Test Sandbox Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8010, help="Bind port (default 8010)")
    args = parser.parse_args()
    print(f"Starting VSL 3D Avatar Sandbox at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
