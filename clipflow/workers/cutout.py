"""She herself cut out of the replay: a small full-length figure beside the main picture, with a dashed line round it
(as in the published videos, docs/EDIT_STUDY.md), to show how the piece looks when worn.

No model: the replay's camera stands still, so the same room without her (`plate_ms`, a moment she is out of the
picture) says what isn't her. The plate is laid over every frame (the beauty filter and the focus move the room by
a few pixels), brought to its light, and what differs by more than a small shift can explain is her.
"""
import subprocess

import numpy as np

W, H = 1080, 1920
SHIFT = 15  # pixels the room may be off after alignment
DIFF = 12
FPS = 30
DASH, GAP = 22, 15
MIN_SHARE = 0.03  # of the frame: less than this isn't her
MAX_JUMP = 0.25  # the figure's area from one frame to the next: more, and the cut-out is broken


class NoCutout(RuntimeError):
    """No clean figure here; the video goes without it."""


def _read(ffmpeg: str, path, start_ms: float, seconds: float, fps: float, speed: float = 1.0) -> np.ndarray:
    raw = subprocess.run([ffmpeg, "-v", "error", "-ss", f"{start_ms / 1000:.3f}", "-t", f"{seconds:.3f}", "-i", str(path),
                          "-an", "-vf", f"setpts=PTS/{speed:.4f},fps={fps},scale={W}:{H}:force_original_aspect_ratio="
                          f"increase,crop={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw[:len(raw) // (W * H * 3) * W * H * 3], np.uint8).reshape(-1, H, W, 3)


def _disc(n: int):
    import cv2

    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def _lab(x):
    import cv2

    return cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)


def _grey(x):
    import cv2

    return cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)


class Plate:
    """The room without her."""

    def __init__(self, frames: np.ndarray):
        import cv2

        if not len(frames):
            raise NoCutout("no picture of the empty room")
        self.im = np.median(frames, 0).astype(np.float32)
        self.keys, self.desc = cv2.SIFT_create(4000).detectAndCompute(_grey(self.im), None)

    def onto(self, frame):
        """The empty room as this frame sees it."""
        import cv2

        keys, desc = cv2.SIFT_create(4000).detectAndCompute(_grey(frame), None)
        if desc is None or self.desc is None or len(desc) < 2:
            raise NoCutout("nothing to align on")
        pairs = [a for a, b in cv2.BFMatcher().knnMatch(self.desc, desc, k=2) if a.distance < 0.75 * b.distance]
        if len(pairs) < 60:
            raise NoCutout(f"only {len(pairs)} points of the room found again")
        m, inside = cv2.findHomography(np.float32([self.keys[a.queryIdx].pt for a in pairs]),
                                       np.float32([keys[a.trainIdx].pt for a in pairs]), cv2.RANSAC, 2.5)
        if m is None or inside.sum() < 50:
            raise NoCutout("the room does not line up")
        return cv2.warpPerspective(self.im, m, (W, H), borderMode=cv2.BORDER_REPLICATE)


def figure(frame, plate: Plate) -> np.ndarray:
    """1 where she is, 0 elsewhere."""
    import cv2

    def soft(x, s):
        return cv2.GaussianBlur(x, (0, 0), s)

    def small(x):
        return cv2.resize(x, (W // 6, H // 6), interpolation=cv2.INTER_AREA)

    im, room = frame.astype(np.float32), plate.onto(frame)
    same = (np.abs(soft(im, 6) - soft(room, 6)).max(2) < 30).astype(np.float32)
    w = small(same)[..., None]
    light = cv2.resize((soft(small(im) * w, 15) + 1) / (soft(small(room) * w, 15) + 1), (W, H))
    a, b = _lab(soft(im, 1.5)), _lab(soft(np.clip(room * light, 0, 255), 1.5))
    k = np.ones((SHIFT, SHIFT), np.uint8)
    off = np.maximum(np.maximum(a - cv2.dilate(b, k), cv2.erode(b, k) - a), 0)
    diff = np.maximum(off[..., 0] * 0.8, np.hypot(off[..., 1], off[..., 2]) * 2.4)
    ratio = (a[..., 0] + 1) / (b[..., 0] + 1)
    plain = np.abs(a - b)
    shadow = (ratio > 0.42) & (ratio < 1.02) & (np.hypot(plain[..., 1], plain[..., 2]) < 9)
    shadow[:int(H * 0.66)] = False  # on the floor
    m = ((diff > DIFF) & ~shadow).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disc(25))
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m)
    for i in range(1, n):
        if st[i, 4] < 9000:
            m[lab == i] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disc(37))
    low = int(H * 0.82)  # a dark edge of the room behind dark clothes bites a notch into them; not between the feet
    m[:low] = cv2.morphologyEx(m[:low], cv2.MORPH_CLOSE, np.ones((75, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise NoCutout("nobody here")
    return (lab == 1 + st[1:, 4].argmax()).astype(np.uint8)


def dashes(mask: np.ndarray, out: np.ndarray) -> None:
    """A dashed white line round the figure, drawn on `out` (an alpha picture)."""
    import cv2

    line = cv2.GaussianBlur(mask, (0, 0), 9)
    found, _ = cv2.findContours((line > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not found:
        return
    c = max(found, key=len)[:, 0, :].astype(np.float32)
    c = np.roll(c, -int(c[:, 1].argmin()), 0)
    c = np.vstack([c, c[:1]])
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    n = max(1, round(along[-1] / (DASH + GAP)))
    step = along[-1] / n
    for i in range(n):
        s = np.linspace(i * step, i * step + step * DASH / (DASH + GAP), 8)
        pts = np.column_stack([np.interp(s, along, c[:, 0]), np.interp(s, along, c[:, 1])])
        cv2.polylines(out, [np.round(pts * 8).astype(np.int32)], False, 255, 5, cv2.LINE_AA, 3)


CUTOUT_VERSION = 5  # in the rendered pictures' cache key: change it when the cut-out is drawn differently
STILL_LEAST, STILL_MOST = 0.02, 0.3  # of the frame a whole standing figure covers
STANDING = 1.7  # height over width at least: head to feet, not a half-length close-up
STILL_RING = 9  # how far out the dashed line runs round the still figure (pixels at its size)


def whole_figure(mask: np.ndarray) -> bool:
    """Her whole figure, standing: her head inside the frame, taller than wide."""
    ys, xs = np.where(mask > 0.5)
    if not len(ys):
        return False
    h, w = mask.shape
    tall, wide = ys.max() - ys.min(), xs.max() - xs.min()
    # her head inside the frame; her feet may touch its bottom (人间晚秋's room is framed so, 2026-12-07)
    return STILL_LEAST < (mask > 0.5).mean() < STILL_MOST and tall > STANDING * wide and ys.min() > 0.03 * h


SAME_OUTFIT = 0.45  # Bhattacharyya distance between the clothes' colours at most (0 the same, 1 nothing alike)


def clothes(im: np.ndarray, soft: np.ndarray):
    """The colours she wears: hue and saturation of the figure below her face (the top fifth is head and hair)."""
    import cv2

    m = (soft > 0.5).astype(np.uint8)
    ys, _ = np.where(m)
    if not len(ys):
        return None
    m[:ys.min() + (ys.max() - ys.min()) // 5] = 0
    h = cv2.calcHist([cv2.cvtColor(im, cv2.COLOR_BGR2HSV)], [0, 1], m, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


NOTCH = 0.025  # of her height: notches narrower than this in her outline close
HOLE_SHARE = 0.03  # an enclosed hole smaller than this share of her figure is a dip in the model's confidence


def solid(soft: np.ndarray) -> np.ndarray:
    """0..1 alpha of her: the segmenter's outline, with the holes it leaves inside large plain fabric filled. Its
    confidence dips mid-skirt and mid-blouse, and a threshold made holes through them (一帘竹吟, 2026-12-07); a hole that
    big is not a gap between her arm and body or her legs, which stay open."""
    import cv2

    hard = (soft > 0.45).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hard)
    if n < 2:
        return np.zeros_like(soft)
    body = (lab == 1 + st[1:, 4].argmax()).astype(np.uint8)
    # a notch open to one side (at her waist, where blouse meets skirt) closes; the gap between her legs is wider
    notch = max(5, round(body.shape[0] * NOTCH))
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, _disc(notch))
    holes = 1 - body
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes)
    area = body.sum()
    for i in range(1, n):
        x, y, w, h, size = st[i]
        inside = x > 0 and y > 0 and x + w < body.shape[1] and y + h < body.shape[0]
        if inside and size < HOLE_SHARE * area:
            body[lab == i] = 1
    edge = np.clip((soft - 0.3) / 0.3, 0, 1)  # the model's own soft edge where it is sure of its outline
    return np.where(cv2.erode(body, np.ones((5, 5), np.uint8)) > 0, 1.0, edge * body).astype(np.float32)


FILLED_AT_MOST = 0.01  # of her figure, filled in by `solid`: more, and the filling is likely the room behind her
UNSURE_AT_MOST = 0.06  # of her figure, where the segmenter is unsure (0.2-0.8): more, and her outline is ragged


def clean_edge(soft: np.ndarray, alpha: np.ndarray) -> bool:
    """Is this cut-out of her clean: no stretch of the room around her kept (a gap between her arm and her body
    filled in, a ragged outline)? The user saw bits of the background round the sticker (2026-12-07)."""
    figure = float((alpha > 0.5).sum())
    if figure == 0:
        return False
    filled = float(((alpha > 0.5) & (soft <= 0.5)).sum())
    unsure = float(((soft > 0.2) & (soft < 0.8)).sum())
    return filled <= FILLED_AT_MOST * figure and unsure <= UNSURE_AT_MOST * figure


def still(cut, path, ffmpeg: str) -> tuple[list, tuple[int, int]]:
    """([one (bgr, alpha)], corner): her whole figure from the first of `cut.in_ms`, `cut.other_ms` that shows it,
    cut out by the person segmenter, with the dashed white line round it. Raises NoCutout."""
    import cv2

    from .segment import available, person

    if not available():
        raise NoCutout("no person segmenter (workers/segment.py)")
    wears = None
    if cut.outfit_ms is not None:  # what she has on at her lines: the still must show the same (一帘竹吟, 2026-12-07:
        ref = _read(ffmpeg, path, cut.outfit_ms, 0.2, 5)  # the longest full-length run near was another jacket)
        wears = clothes(ref[0], person(ref[0])) if len(ref) else None
    for at in [cut.in_ms, *cut.other_ms]:
        frames = _read(ffmpeg, path, at, 0.2, 5)
        if not len(frames):
            continue
        im = frames[0]
        soft = person(im)
        if not whole_figure(soft):
            continue
        if wears is not None:
            mine = clothes(im, soft)
            if mine is None or cv2.compareHist(wears, mine, cv2.HISTCMP_BHATTACHARYYA) > SAME_OUTFIT:
                continue
        hard = (soft > 0.5).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(hard)
        if n < 2:
            continue
        keep = lab == 1 + st[1:, 4].argmax()  # her, not a hand or a hanger at the edge
        soft = np.where(keep, soft, 0)
        ys, xs = np.where(keep)
        pad = 60
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
        size = (round((x1 - x0) * cut.height / (y1 - y0)), cut.height)
        margin = 20
        box = (size[1] + 2 * margin, size[0] + 2 * margin)
        inner = (slice(margin, -margin), slice(margin, -margin))
        a, pic = np.zeros(box, np.float32), np.zeros((*box, 3), np.float32)
        grown, ring = np.zeros(box, np.float32), np.zeros(box, np.uint8)
        alpha = solid(soft[y0:y1, x0:x1])
        if not clean_edge(soft[y0:y1, x0:x1], alpha):
            continue
        a[inner] = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
        pic[inner] = cv2.resize(im[y0:y1, x0:x1].astype(np.float32), size, interpolation=cv2.INTER_AREA)
        grown[inner] = cv2.resize((alpha > 0.5).astype(np.float32), size, interpolation=cv2.INTER_AREA)
        dashes(cv2.dilate(grown, _disc(STILL_RING)), ring)  # close round her, as the editors draw it
        white = ring.astype(np.float32) / 255 * (1 - a)
        both = a + white
        pic = (pic * a[..., None] + 255 * white[..., None]) / np.maximum(both, 1e-3)[..., None]
        return [(np.clip(pic, 0, 255).astype(np.uint8), both)], (round(cut.x - box[1] / 2), round(cut.bottom - box[0] + margin))
    raise NoCutout("no moment shows her whole figure")


def sequence(cut, path, ffmpeg: str) -> tuple[list, tuple[int, int]]:
    """([(bgr, alpha) per frame], (x, y) of their top left corner on the canvas). Raises NoCutout."""
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    if getattr(cut, "still", False):
        return still(cut, path, ffmpeg)

    seconds = (cut.end_ms - cut.at_ms) / 1000
    plate = Plate(_read(ffmpeg, path, cut.plate_ms, 5, 2))
    src = _read(ffmpeg, path, cut.in_ms, seconds * cut.speed + 0.4, FPS, cut.speed)[:round(seconds * FPS)]
    if len(src) < round(seconds * FPS) - 2:
        raise NoCutout("not enough footage")
    with ThreadPoolExecutor(max_workers=8) as pool:
        raw = np.stack(list(pool.map(lambda f: figure(f, plate), src)))
    share = raw.reshape(len(raw), -1).mean(1)
    if share.min() < MIN_SHARE:
        raise NoCutout(f"too little of her: {share.min():.3f}")
    jump = (np.abs(np.diff(share)) / share[:-1]).max()
    if jump > MAX_JUMP:
        raise NoCutout(f"the figure jumps: {jump:.2f}")
    steady = [raw[max(0, i - 2):i + 3].mean(0) for i in range(len(raw))]  # what five frames agree on
    slow = [raw[max(0, i - 5):i + 6].mean(0) for i in range(len(raw))]  # the line moves calmly
    ys, xs = np.where(raw.any(0))
    pad = 60
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
    size = (round((x1 - x0) * cut.height / (y1 - y0)), cut.height)
    margin = 20
    box = (size[1] + 2 * margin, size[0] + 2 * margin)
    inner = (slice(margin, -margin), slice(margin, -margin))

    def scaled(x):
        return cv2.resize(x.astype(np.float32), size, interpolation=cv2.INTER_AREA)

    out = []
    for im, m, line in zip(src, steady, slow, strict=True):
        hard = (m[y0:y1, x0:x1] > 0.5).astype(np.float32)
        edge = np.clip((cv2.GaussianBlur(hard, (0, 0), 5) - 0.5) * 3.2 + 0.1, 0, 1)
        a, pic = np.zeros(box, np.float32), np.zeros((*box, 3), np.float32)
        grown, ring = np.zeros(box, np.float32), np.zeros(box, np.uint8)
        a[inner], pic[inner] = cv2.GaussianBlur(scaled(edge), (0, 0), 0.8), scaled(im[y0:y1, x0:x1])
        grown[inner] = scaled(line[y0:y1, x0:x1] > 0.5)
        dashes(cv2.dilate(grown, _disc(25)), ring)
        white = ring.astype(np.float32) / 255 * (1 - a)
        both = a + white
        pic = (pic * a[..., None] + 255 * white[..., None]) / np.maximum(both, 1e-3)[..., None]
        out.append((np.clip(pic, 0, 255).astype(np.uint8), both))
    return out, (round(cut.x - box[1] / 2), round(cut.bottom - box[0] + margin))


def stamp(im, piece, corner, grow: float = 1.0, fade: float = 1.0):
    """The figure onto a frame, in place."""
    import cv2

    pic, alpha = piece
    x, y = corner
    if grow != 1:
        h, w = alpha.shape
        size = (max(2, round(w * grow)), max(2, round(h * grow)))
        pic, alpha = cv2.resize(pic, size), cv2.resize(alpha, size)
        x, y = x + (w - size[0]) // 2, y + h - size[1]
    h, w = alpha.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(im.shape[1], x + w), min(im.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return im
    a = (alpha[y0 - y:y1 - y, x0 - x:x1 - x] * fade)[..., None]
    part = im[y0:y1, x0:x1]
    im[y0:y1, x0:x1] = (part * (1 - a) + pic[y0 - y:y1 - y, x0 - x:x1 - x] * a).astype(np.uint8)
    return im


def placed(im, seq, at_ms: float, start_ms: int, end_ms: int):
    """`seq` (from `sequence`) onto the frame at `at_ms` of the video: it springs up, and goes with a short fade."""
    pieces, corner = seq
    t = at_ms - start_ms
    i = int(t * FPS / 1000 + 0.01)
    if not 0 <= i or at_ms >= end_ms:
        return im
    x = min(1.0, t / 260)
    grow = 1 + 2.2 * (x - 1) ** 3 + 1.2 * (x - 1) ** 2 if x < 1 else 1.0  # past full size, then back
    return stamp(im, pieces[min(i, len(pieces) - 1)], corner, max(0.05, grow), min(1.0, x * 3, (end_ms - at_ms) / 120))


DETAIL_FRAME_VERSION = 3


def frame_effect(im, box, t: float, remaining: float, style: str):
    """Keep the detail sharp while the surroundings soften and its outline fades in."""
    import cv2

    h, w = im.shape[:2]
    cx, cy, bw, bh = box
    x0, x1 = max(8, round((cx - bw / 2) * w)), min(w - 8, round((cx + bw / 2) * w))
    y0, y1 = max(8, round((cy - bh / 2) * h)), min(h - 8, round((cy + bh / 2) * h))
    on = min(1.0, max(0.0, t / 0.17), max(0.0, remaining / 0.11))
    if on == 0 or min(x1 - x0, y1 - y0) < 24:
        return im
    small = cv2.resize(im, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    spotlight = style == "spotlight"
    back = cv2.resize(cv2.GaussianBlur(small, (0, 0), 9 if spotlight else 4.5), (w, h))
    strength = on * (0.92 if spotlight else 0.58)
    out = cv2.addWeighted(back, strength, im, 1 - strength, 0)
    out[y0:y1, x0:x1] = im[y0:y1, x0:x1]
    if spotlight:
        marks = out.copy()
        cv2.rectangle(marks, (x0, y0), (x1, y1), (252, 252, 252), 3, cv2.LINE_AA)
        mx, my = (x0 + x1) // 2, (y0 + y1) // 2
        for point in ((mx, y0), (mx, y1), (x0, my), (x1, my)):
            cv2.circle(marks, point, 8, (252, 252, 252), -1, cv2.LINE_AA)
        return cv2.addWeighted(marks, on, out, 1 - on, 0, dst=out)
    length = min(52, round(min(x1 - x0, y1 - y0) * 0.17))
    corners = [
        np.array([(x + dx * length, y), (x, y), (x, y + dy * length)], dtype=np.int32)
        for x, dx in ((x0, 1), (x1, -1)) for y, dy in ((y0, 1), (y1, -1))
    ]
    # Paint on a copy so the corner marks fade in with the effect, without altering the source buffer.
    marks = out.copy()
    cv2.polylines(marks, corners, False, (55, 50, 48), 6, cv2.LINE_AA)
    cv2.polylines(marks, corners, False, (229, 245, 255), 3, cv2.LINE_AA)
    cv2.addWeighted(marks, on * 0.92, out, 1 - on * 0.92, 0, dst=out)
    return out
