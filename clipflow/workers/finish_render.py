"""The finished look and sound, frame by frame and sample by sample (what to do is in clipflow/finish.py).

- picture: replay frames made smooth (played slightly faster where there is room, otherwise in-between
  frames from optical flow), exposure levelled, sharpened, the push / pull / settle;
- voice: one track for the whole video, cleaned, every line at the same level, joined with short
  cross-fades;
- text: white with a thin dark edge and a soft shadow, never a box.
"""
import subprocess

import numpy as np

from ..finish import said

SPEED_MAX = 1.38  # 22 fps played at 30
VOICE_AF = ("highpass=f=85:p=2,highpass=f=85:p=2,afftdn=nr=9:nf=-38:tn=1,equalizer=f=250:t=q:w=1:g=-1.5,"
            "equalizer=f=3200:t=q:w=1:g=2,deesser=i=0.15")
SR = 48000
JOIN_MS = 20
LEVEL = 0.1  # RMS of her speech in every line


# ---- picture --------------------------------------------------------------------------------------

def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def fps_of(path, ffprobe: str) -> float:
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip().split(",")[0]
    num, _, den = out.partition("/")
    try:
        return float(num) / float(den or 1) or 30.0
    except (ValueError, ZeroDivisionError):
        return 30.0


def decode(ffmpeg: str, path, t0: float, seconds: float, vf: str, w: int, h: int):
    """Frames as (h, w, 3) BGR arrays."""
    p = subprocess.Popen([ffmpeg, "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{seconds:.3f}", "-i", str(path), "-an",
                          "-vf", f"{vf}scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while len(b := p.stdout.read(w * h * 3)) == w * h * 3:
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.terminate()
        p.wait()


class Between:
    """The picture between two frames, `t` of the way: both warped along the optical flow and blended.
    Where the flow of the two directions disagrees (fast hands, hair) the nearer frame alone is used."""

    def __init__(self, w: int, h: int):
        import cv2

        self.cv2, self.w, self.h = cv2, w, h
        self.size = (w // 3, h // 3)
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.small = np.dstack(np.meshgrid(np.arange(self.size[0], dtype=np.float32),
                                           np.arange(self.size[1], dtype=np.float32)))
        self.of = None  # the pair the flow was computed for

    def flows(self, a, b):
        cv2 = self.cv2
        ga, gb = (cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), self.size, interpolation=cv2.INTER_AREA) for x in (a, b))
        if cv2.absdiff(ga, gb).mean() > 40:  # two different shots: nothing lies between them
            return None
        ab, ba = self.dis.calc(ga, gb, None), self.dis.calc(gb, ga, None)
        back = cv2.remap(ba, self.small + ab, None, cv2.INTER_LINEAR)
        bad = (np.linalg.norm(ab + back, axis=2) > 1.5).astype(np.float32)
        bad = cv2.GaussianBlur(cv2.dilate(bad, np.ones((5, 5), np.uint8)), (0, 0), 3)
        return ab, ba, cv2.resize(bad, (self.w, self.h))

    def warp(self, im, flow, t: float):
        """`im` moved by -t of `flow`; the map is enlarged, not computed, at full size."""
        cv2 = self.cv2
        k = self.w / self.size[0]
        at = cv2.resize((self.small - t * flow + 0.5) * k - 0.5, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return cv2.remap(im, at, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def __call__(self, a, b, t: float):
        if t <= 0.03 or a is b:
            return a
        if t >= 0.97:
            return b
        cv2 = self.cv2
        if self.of is None or self.of[0] is not a or self.of[1] is not b:
            self.of = (a, b, self.flows(a, b))
        near = a if t < 0.5 else b
        if self.of[2] is None:
            return near
        ab, ba, bad = self.of[2]
        mid = cv2.addWeighted(self.warp(a, ab, t), 1 - t, self.warp(b, ba, 1 - t), t, 0)
        return cv2.blendLinear(mid, near, 1 - bad, bad)


def frames(item, path, ffmpeg: str, ffprobe: str, n: int, w: int, h: int, fps: int):
    """`n` frames of the item at `fps`; the last one held if the footage runs out."""
    t0 = item.in_ms / 1000
    rate = fps_of(path, ffprobe) if item.smooth != "none" else 60.0
    if item.smooth == "none" or rate >= fps - 1:
        it = decode(ffmpeg, path, t0, n / fps + 0.2, f"fps={fps},", w, h)
    elif item.smooth == "speed" and fps / rate <= SPEED_MAX:  # every source frame once, at 30 a second
        it = decode(ffmpeg, path, t0, n / rate + 0.3, f"fps={rate:.5f},", w, h)
    else:
        it = decode(ffmpeg, path, t0, n / fps + 4 / rate, f"fps={rate:.5f},", w, h)
        between = Between(w, h)
        k, a = 0, next(it, None)
        b = next(it, a)
        for i in range(n):
            pos = i / fps * rate
            while k < int(pos):
                a, b, k = b, next(it, b), k + 1
            yield between(a, b, pos - k) if a is not None else None
        it.close()
        return
    last = None
    for _ in range(n):
        last = next(it, last)
        yield last
    it.close()


def level(sample) -> np.ndarray:
    """A look-up table that brings a live picture to a common brightness; mild, so she keeps her colours."""
    import cv2

    h, w = sample.shape[:2]
    g = float(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)[int(.15 * h):int(.95 * h), int(.1 * w):int(.9 * w)].mean())
    gamma = float(np.clip(np.log(122 / 255) / np.log(min(250.0, max(60.0, g)) / 255), 0.75, 1.12))
    return np.clip(255 * (np.arange(256) / 255.0) ** gamma, 0, 255).astype(np.uint8)


def zoom(im, z: float, cx: float, cy: float):
    import cv2

    h, w = im.shape[:2]
    if z <= 1.0005:
        return im
    x = min(max(cx * w - w / z / 2, 0), w - w / z)
    y = min(max(cy * h - h / z / 2, 0), h - h / z)
    return cv2.warpAffine(im, np.float32([[z, 0, -x * z], [0, z, -y * z]]), (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def finished_frames(item, path, ffmpeg, ffprobe, n, w, h, fps):
    import cv2

    table = None
    for k, im in enumerate(frames(item, path, ffmpeg, ffprobe, n, w, h, fps)):
        if im is None:
            raise RuntimeError(f"no frames in {path} at {item.in_ms} ms")
        if item.live:
            table = level(im) if table is None else table
            im = cv2.LUT(im, table)
        im = cv2.addWeighted(im, 1.38, cv2.GaussianBlur(im, (0, 0), 1.6 if item.live else 1.2), -0.38, 0)
        z0, z1 = item.zoom
        z = z0 + (z1 - z0) * ease(k / max(1, n - 1))
        if item.punch and k / fps < 0.16:
            z *= 1 + 0.10 * (1 - ease(k / fps / 0.16))
        yield zoom(im, z, *item.focus)


# ---- voice ----------------------------------------------------------------------------------------

def _pcm(ffmpeg, path, start_ms: float, ms: float, af: str) -> np.ndarray:
    pre = min(500.0, start_ms)  # the filters settle before the part that is kept
    raw = subprocess.run([ffmpeg, "-v", "error", "-ss", f"{(start_ms - pre) / 1000:.3f}", "-t",
                          f"{(ms + pre + 300) / 1000:.3f}", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                          *(["-af", af] if af else []), "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    o, n = int(pre * SR / 1000), int(ms * SR / 1000)
    x = x[o:o + n]
    return np.pad(x, (0, n - len(x))) if len(x) < n else x.copy()


def _speech_rms(x: np.ndarray, vad) -> float:
    v = vad(np.interp(np.arange(0, len(x), SR / 16000), np.arange(len(x)), x).astype(np.float32))
    if v is not None and len(v):
        mask = np.repeat(v > 0.6, 1536)[:len(x)]
        if mask.any():
            x = x[:len(mask)][mask]
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def voice_track(audio: list, total_ms: int, ffmpeg: str, path_of, vad) -> np.ndarray:
    """Every spoken piece at its place. Pieces that run straight on in the source are one; others meet in a
    cross-fade half of which lies on each side of the cut, so nothing moves."""
    out = np.zeros(int(total_ms * SR / 1000) + SR, np.float32)
    runs: list[dict] = []
    for a in sorted(audio, key=lambda a: a.at_ms):
        r = runs[-1] if runs else None
        on = r and r["asset"] == a.asset_id and abs(r["out"] - a.in_ms) <= 2 and abs(r["at"] + r["out"] - r["in"] - a.at_ms) <= 2
        line = 0 if r is None else r["line"] + (1 if a.fade_in else 0)
        if on and line == r["line"]:
            r["out"] = a.out_ms
        else:
            runs.append({"asset": a.asset_id, "in": a.in_ms, "out": a.out_ms, "at": a.at_ms, "line": line,
                         "live": a.kind == "live"})
    half = JOIN_MS // 2
    clips = []
    for r in runs:
        lead = min(half, r["in"])
        x = _pcm(ffmpeg, path_of(r["asset"]), r["in"] - lead, r["out"] - r["in"] + lead + half, VOICE_AF if r["live"] else "")
        clips.append((r, lead, x))
    for line in {r["line"] for r, _, _ in clips}:  # one level for every line
        xs = [x for r, _, x in clips if r["line"] == line]
        rms = _speech_rms(np.concatenate(xs), vad)
        for x in xs:
            x *= float(np.clip(LEVEL / rms, 0.1, 12)) if rms > 1e-5 else 1.0
    for r, lead, x in clips:
        f = max(1, (lead + half) * SR // 1000)
        ramp = np.sin(np.linspace(0, np.pi / 2, f, dtype=np.float32))
        if len(x) > 2 * f:
            x[:f] *= ramp
            x[-f:] *= ramp[::-1]
        i = max(0, int((r["at"] - lead) * SR / 1000))
        x = x[max(0, -int((r["at"] - lead) * SR / 1000)):]
        j = min(len(out), i + len(x))
        out[i:j] += x[:j - i]
    return out[:int(total_ms * SR / 1000)]


# ---- text -----------------------------------------------------------------------------------------

EDGE = "&H2E3A33&"


def _ts(ms: int) -> str:
    c = max(0, round(ms / 10))
    return f"{c // 360000}:{c // 6000 % 60:02d}:{c // 100 % 60:02d}.{c % 100:02d}"


def _safe(text: str) -> str:
    return text.replace("\\", "").replace("{", "").replace("}", "").replace("\n", " ")


LOOK = {"title": r"\i1\bord3\shad2\fad(0,180)\fscx104\fscy104\t(0,260,\fscx100\fscy100)",
        "subtitle": r"\i1\bord2\shad2\fad(0,180)", "note": r"\bord2\shad1\fad(80,80)",
        "number": r"\bord3\shad2\fscx60\fscy60\t(0,120,\fscx108\fscy108)\t(120,200,\fscx100\fscy100)\fad(60,80)"}
LOOK["label"] = LOOK["number"]


def ass(timeline, font: str = "Microsoft YaHei") -> str:
    lines = []

    def put(layer, a, b, tags, text):
        lines.append(f"Dialogue: {layer},{_ts(a)},{_ts(b)},D,,0,0,0,,{{{tags}}}{_safe(text)}")

    for c in timeline.captions:
        text = c.text.strip("，,。 ")
        size = min(66, 960 // max(1, len(said(text))))
        pos = rf"\an5\pos(540,{1462 if c.position == 'bottom' else 330})\fs{size}\fad(90,60)"
        # a soft shadow underneath, then white text with a thin dark edge: it reads on white trousers too
        put(2, c.start_ms, c.end_ms, rf"{pos}\bord7\blur9\shad0\1a&HFF&\3c&H000000&\3a&H70&", text)
        put(3, c.start_ms, c.end_ms, rf"{pos}\bord3\blur0.8\shad0\1c&HFFFFFF&\3c{EDGE}", text)
    for o in timeline.overlays:
        put(6, o.start_ms, o.end_ms, rf"\an5\pos({o.x},{o.y})\fs{o.size}\1c&HFFFFFF&\3c&H3A4A42&{LOOK[o.kind]}", o.text)
    if card := timeline.end_card:
        y = 700
        for n, text in enumerate(card.lines):
            put(6, card.start_ms, card.end_ms, rf"\an5\pos(540,{y})\fs{68 if n else 110}\bord4\shad2\3c&H3A4A42&\fad(200,0)", text)
            y += 110 if n else 160
    return ("[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 2\n"
            "ScaledBorderAndShadow: yes\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, "
            "SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, "
            "Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: D,{font},60,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            + "\n".join(lines) + "\n")
