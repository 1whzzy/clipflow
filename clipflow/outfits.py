"""Where in a replay she wears the same outfit: spans between changes of what is on her torso. No model, colour only.

Ingestion found a product's stretches by what she says (商品定位), and missed where she wears it without the words
the search looks for: 亦安时予 is on camera for most of the first 15 min of 10.31（1）, and nothing was filed there for it
(2026-12-04). The spans are what the picture check (agents/worn.py) then asks about: one question per span, not per frame.
"""
import subprocess

import numpy as np

STEP_S = 5  # one frame every this many seconds
W, H = 90, 160
TORSO = (0.45, 0.80, 0.25, 0.75)  # rows, columns of the frame where her top is when she stands at the camera
SMOOTH = 3  # frames either side averaged: a hand, a turn or a close-up for a moment is no change of outfit
CHANGE = 0.16  # Bhattacharyya distance between neighbouring averages that is a change (the 90th percentile on 10.31（1）)
LEAST_S = 60  # a span is at least this long


def torso_hist(frame: np.ndarray) -> np.ndarray:
    import cv2

    a, b, c, d = TORSO
    part = frame[int(H * a):int(H * b), int(W * c):int(W * d)]
    hist = cv2.calcHist([cv2.cvtColor(part, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten().astype(np.float32)


def spans_of(hists: np.ndarray, step_s: int = STEP_S, change: float = CHANGE, least_s: int = LEAST_S) -> list[tuple[int, int]]:
    """[(start_ms, end_ms)] of the outfit spans, from one torso histogram per `step_s`."""
    import cv2

    n = len(hists)
    if not n:
        return []
    avg = np.array([hists[max(0, i - SMOOTH):i + SMOOTH + 1].mean(0) for i in range(n)], np.float32)
    least = max(1, least_s // step_s)
    cuts = [0]
    for i in range(1, n):
        if i - cuts[-1] >= least and cv2.compareHist(avg[i - 1], avg[i], cv2.HISTCMP_BHATTACHARYYA) > change:
            cuts.append(i)
    if n - cuts[-1] < least // 2 and len(cuts) > 1:  # a stub at the end joins the span before
        cuts.pop()
    cuts.append(n)
    return [(a * step_s * 1000, b * step_s * 1000) for a, b in zip(cuts, cuts[1:])]


def outfit_spans(path: str, ffmpeg: str) -> list[tuple[int, int]]:
    """The outfit spans of a video file (key frames only: a 5 h replay reads in a few minutes)."""
    raw = subprocess.run([ffmpeg, "-v", "error", "-skip_frame", "nokey", "-i", str(path), "-vf",
                          f"fps=1/{STEP_S},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True, stdin=subprocess.DEVNULL).stdout
    frames = np.frombuffer(raw[:len(raw) // (W * H * 3) * W * H * 3], np.uint8).reshape(-1, H, W, 3)
    return spans_of(np.array([torso_hist(f) for f in frames]))
