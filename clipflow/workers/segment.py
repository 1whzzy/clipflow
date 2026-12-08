"""Where she is in a frame: MediaPipe's person segmenter (selfie_multiclass_256x256, Apache-2.0, on this machine, no
model call). Installed 2026-12-07 for the outfit cut-out: matting her against an empty-room plate lost a dark skirt in
front of a dark wall (workers/cutout.py), which the segmenter keeps.

    models/mediapipe/selfie_multiclass_256x256.tflite
"""
import threading
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[2] / "models" / "mediapipe" / "selfie_multiclass_256x256.tflite"
_lock = threading.Lock()
_segmenter = None


def available() -> bool:
    if not MODEL.exists():
        return False
    try:
        import mediapipe  # noqa: F401
    except ImportError:
        return False
    return True


def _model():
    global _segmenter
    if _segmenter is None:
        from mediapipe.tasks.python import BaseOptions, vision

        _segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)), output_confidence_masks=True))
    return _segmenter


def _once(bgr: np.ndarray) -> np.ndarray:
    import cv2
    import mediapipe as mp

    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    with _lock:  # one segmenter, one frame at a time
        found = _model().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return 1.0 - np.squeeze(found.confidence_masks[0].numpy_view()).astype(np.float32)  # 1 - background


def person(bgr: np.ndarray, pad: int = 40) -> np.ndarray:
    """0..1 per pixel: how surely it is her. Asked twice: on the frame, then on the part of it where she is, so a
    full-length figure (a sixth of the frame) gets the model's whole resolution."""
    rough = _once(bgr)
    ys, xs = np.where(rough > 0.5)
    if not len(ys):
        return rough
    h, w = bgr.shape[:2]
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad)
    out = np.zeros_like(rough)
    out[y0:y1, x0:x1] = _once(bgr[y0:y1, x0:x1])
    return out
