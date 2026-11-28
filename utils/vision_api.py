"""
utils/vision_api.py — Optional free Hugging Face vision helpers.

What this DOES:
  - Richer scene / object description (image caption)
  - Optional face emotion estimate (soft labels only)
  - Optional gender estimate (soft labels only)

What this does NOT do:
  - Identify a person's real name or identity
  - Match faces to a database
  - Replace human verification

Requires env HF_API_TOKEN (free at https://huggingface.co/settings/tokens).
All features are no-ops when the token is missing or FACE_ATTRIBUTES is off.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

HF_API_TOKEN = os.environ.get("HF_API_TOKEN", "").strip()
HF_ENABLED = bool(HF_API_TOKEN)

# Free-tier friendly models (may change; override via env if needed)
HF_CAPTION_MODEL = os.environ.get(
    "HF_CAPTION_MODEL", "Salesforce/blip-image-captioning-base"
)
HF_EMOTION_MODEL = os.environ.get(
    "HF_EMOTION_MODEL", "trpakov/vit-face-expression"
)
# Gender is sensitive — optional model, off unless explicitly enabled
HF_GENDER_MODEL = os.environ.get(
    "HF_GENDER_MODEL", "rizvandwiki/gender-classification-2"
)

_HF_URL = "https://api-inference.huggingface.co/models/{model}"


def hf_configured() -> bool:
    return HF_ENABLED


def _encode_jpeg(bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Could not encode frame")
    return buf.tobytes()


def _hf_post(model: str, image_bytes: bytes, timeout: int = 25) -> Any:
    if not HF_API_TOKEN:
        raise RuntimeError("HF_API_TOKEN not set")
    url = _HF_URL.format(model=model)
    req = urllib.request.Request(
        url,
        data=image_bytes,
        headers={
            "Authorization": f"Bearer {HF_API_TOKEN}",
            "Content-Type": "application/octet-stream",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def caption_image(bgr: np.ndarray) -> Dict[str, Any]:
    """Return a short English scene caption for the frame/crop."""
    if not HF_ENABLED:
        return {"ok": False, "error": "Set HF_API_TOKEN for AI captions (free HF account)."}
    try:
        raw = _hf_post(HF_CAPTION_MODEL, _encode_jpeg(bgr))
        # BLIP responses vary: [{"generated_text": "..."}] or {"generated_text": "..."}
        text = ""
        if isinstance(raw, list) and raw:
            text = raw[0].get("generated_text") or raw[0].get("caption") or str(raw[0])
        elif isinstance(raw, dict):
            if "error" in raw:
                return {"ok": False, "error": str(raw.get("error"))}
            text = raw.get("generated_text") or raw.get("caption") or str(raw)
        else:
            text = str(raw)
        return {"ok": True, "caption": text.strip()}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")[:300]
        return {"ok": False, "error": f"HF HTTP {e.code}: {body}"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _largest_face_crop(bgr: np.ndarray) -> Optional[np.ndarray]:
    """OpenCV Haar cascade face crop (no identity). Returns BGR crop or None."""
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if faces is None or len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        pad = int(0.15 * max(w, h))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(bgr.shape[1], x + w + pad)
        y2 = min(bgr.shape[0], y + h + pad)
        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return crop
    except Exception:
        return None


def _top_label(raw: Any) -> Tuple[str, float]:
    """Parse HF classification list → (label, score)."""
    rows = raw
    if isinstance(raw, dict) and "error" in raw:
        return "", 0.0
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        rows = raw[0]
    if not isinstance(rows, list) or not rows:
        return "", 0.0
    best = max(rows, key=lambda r: float(r.get("score", 0) or 0))
    return str(best.get("label", "")), float(best.get("score", 0) or 0)


def analyze_face_attributes(bgr: np.ndarray, want_gender: bool = False) -> Dict[str, Any]:
    """
    Soft estimates only. Never a real name / identity.
    """
    out: Dict[str, Any] = {
        "ok": True,
        "face_found": False,
        "emotion": None,
        "emotion_confidence": 0.0,
        "gender": None,
        "gender_confidence": 0.0,
        "disclaimer": "Estimates only — not identity. Not for legal or hiring decisions.",
    }
    if not HF_ENABLED:
        out["ok"] = False
        out["error"] = "Set HF_API_TOKEN for face attribute estimates."
        return out

    crop = _largest_face_crop(bgr)
    if crop is None:
        out["message"] = "No clear face found in frame."
        return out
    out["face_found"] = True
    img = _encode_jpeg(crop, quality=90)

    try:
        emo_raw = _hf_post(HF_EMOTION_MODEL, img)
        label, score = _top_label(emo_raw)
        if label:
            out["emotion"] = label
            out["emotion_confidence"] = round(score, 3)
    except Exception as e:
        out["emotion_error"] = str(e)

    if want_gender:
        try:
            g_raw = _hf_post(HF_GENDER_MODEL, img)
            label, score = _top_label(g_raw)
            if label:
                out["gender"] = label
                out["gender_confidence"] = round(score, 3)
        except Exception as e:
            out["gender_error"] = str(e)

    return out


def local_scene_summary(detected_labels: Optional[List[str]] = None) -> Dict[str, Any]:
    """Offline fallback when HF_API_TOKEN is not set."""
    labels = [str(x).strip() for x in (detected_labels or []) if str(x).strip()]
    if not labels:
        return {
            "ok": True,
            "caption": "Live frame captured. No extra AI caption (set HF_API_TOKEN for richer description).",
            "source": "local",
        }
    seen = set()
    uniq = []
    for lb in labels:
        k = lb.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(lb)
    return {
        "ok": True,
        "caption": "Visible in frame: " + ", ".join(uniq[:12]),
        "source": "local",
    }


def analyze_frame(
    bgr: np.ndarray,
    *,
    caption: bool = True,
    face_attrs: bool = False,
    gender: bool = False,
    detected_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Full optional analysis bundle for one BGR image."""
    result: Dict[str, Any] = {
        "person_identity": None,
        "identity_note": "This system never resolves a person's real name or legal identity.",
        "hf_configured": HF_ENABLED,
    }
    if caption:
        if HF_ENABLED:
            result["caption"] = caption_image(bgr)
        else:
            result["caption"] = local_scene_summary(detected_labels)
    if face_attrs:
        if HF_ENABLED:
            result["face"] = analyze_face_attributes(bgr, want_gender=gender)
        else:
            result["face"] = {
                "ok": False,
                "face_found": False,
                "error": "Emotion/gender needs free HF_API_TOKEN (see EASY_SETUP.txt).",
            }
    return result
