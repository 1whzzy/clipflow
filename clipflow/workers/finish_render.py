"""The finished look and sound, frame by frame and sample by sample (what to do is in clipflow/finish.py).

- picture: replay frames made smooth (played slightly faster where there is room, otherwise in-between
  frames from optical flow), exposure levelled, sharpened, the push / pull / settle;
- voice: one track for the whole video, cleaned, every line at the same level, joined with short
  cross-fades;
- text: white with a thin dark edge and a soft shadow, never a box.
"""
import re
import subprocess

import numpy as np

from ..finish import said
from .cutout import frame_effect

SPEED_MAX = 1.38  # 22 fps played at 30
VOICE_AF = ("highpass=f=85:p=2,highpass=f=85:p=2,afftdn=nr=9:nf=-38:tn=1,equalizer=f=250:t=q:w=1:g=-1.5,"
            "equalizer=f=3200:t=q:w=1:g=2,deesser=i=0.15")
# a synthetic voice-over: its peaks stood 18 dB over its loudness, so the loudness pass could only raise it to -14.6
# LUFS before the peaks hit the ceiling, and every material-mode video failed the -12 target (2026-12-03). Held
# evenly instead, it lands at -12.1.
VOICEOVER_AF = ("highpass=f=80,acompressor=threshold=-32dB:ratio=8:attack=0.5:release=60:knee=4:makeup=3,"
                "alimiter=limit=0.2:attack=0.5:release=15:level=false")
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


# A frame is 6 MB and every step makes a new one. Windows hands such memory out page by page, one thread at a
# time, so eight pictures rendered side by side mostly waited for it (2026-12-01: 22 s whatever the thread count).
# So buffers are kept: a decoded frame is valid until KEEP more are read, a finished one until the next.
KEEP = 4


def decode(ffmpeg: str, path, t0: float, seconds: float, vf: str, w: int, h: int):
    """Frames as (h, w, 3) BGR arrays, in KEEP buffers used in turn."""
    p = subprocess.Popen([ffmpeg, "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{seconds:.3f}", "-i", str(path), "-an",
                          "-vf", f"{vf}scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ring, k = [np.empty((h, w, 3), np.uint8) for _ in range(KEEP)], 0
    try:
        while True:
            im, k = ring[k % KEEP], k + 1
            view, got = memoryview(im).cast("B"), 0
            while got < len(view) and (n := p.stdout.readinto(view[got:])):
                got += n
            if got < len(view):
                break
            yield im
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
        self.of = None  # the flow of the current pair; None: not computed yet
        self.maps = [np.empty((h, w, 2), np.float32) for _ in range(2)]
        self.out = [np.empty((h, w, 3), np.uint8) for _ in range(4)]
        self.weight = np.empty((h, w), np.float32)
        self.rest = np.empty((h, w), np.float32)

    def flows(self, a, b):
        cv2 = self.cv2
        ga, gb = (cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), self.size, interpolation=cv2.INTER_AREA) for x in (a, b))
        if cv2.absdiff(ga, gb).mean() > 40:  # two different shots: nothing lies between them
            return None
        ab, ba = self.dis.calc(ga, gb, None), self.dis.calc(gb, ga, None)
        back = cv2.remap(ba, self.small + ab, None, cv2.INTER_LINEAR)
        bad = (np.linalg.norm(ab + back, axis=2) > 1.5).astype(np.float32)
        bad = cv2.GaussianBlur(cv2.dilate(bad, np.ones((5, 5), np.uint8)), (0, 0), 3)
        cv2.resize(bad, (self.w, self.h), dst=self.weight)
        np.subtract(1, self.weight, out=self.rest)
        return ab, ba

    def warp(self, im, flow, t: float, n: int):
        """`im` moved by -t of `flow`; the map is enlarged, not computed, at full size."""
        cv2 = self.cv2
        k = self.w / self.size[0]
        at = cv2.resize((self.small - t * flow + 0.5) * k - 0.5, (self.w, self.h), dst=self.maps[n],
                        interpolation=cv2.INTER_LINEAR)
        return cv2.remap(im, at, None, cv2.INTER_LINEAR, dst=self.out[n], borderMode=cv2.BORDER_REPLICATE)

    def next_pair(self) -> None:
        self.of = None

    def __call__(self, a, b, t: float):
        if t <= 0.03 or a is b:
            return a
        if t >= 0.97:
            return b
        cv2 = self.cv2
        if self.of is None:
            self.of = self.flows(a, b) or ()
        near = a if t < 0.5 else b
        if not self.of:
            return near
        ab, ba = self.of
        mid = cv2.addWeighted(self.warp(a, ab, t, 0), 1 - t, self.warp(b, ba, 1 - t, 1), t, 0, dst=self.out[2])
        return cv2.blendLinear(mid, near, self.rest, self.weight, dst=self.out[3])


def frames(item, path, ffmpeg: str, ffprobe: str, n: int, w: int, h: int, fps: int):
    """`n` frames of the item at `fps`; the last one held if the footage runs out."""
    t0 = item.in_ms / 1000
    if item.speed != 1:
        it, last = decode(ffmpeg, path, t0, n / fps * item.speed + 0.3, f"setpts=PTS/{item.speed:.4f},fps={fps},", w, h), None
        for _ in range(n):
            last = next(it, last)
            yield last
        it.close()
        return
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
                between.next_pair()
            yield between(a, b, pos - k) if a is not None else None
        it.close()
        return
    last = None
    for _ in range(n):
        last = next(it, last)
        yield last
    it.close()


def level(sample, *, lift_only: bool = False) -> np.ndarray:
    """A look-up table that brings a live picture to a common brightness; mild, so she keeps her colours."""
    import cv2

    h, w = sample.shape[:2]
    g = float(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)[int(.15 * h):int(.95 * h), int(.1 * w):int(.9 * w)].mean())
    target, min_gamma, max_gamma = (135, 0.89, 1.0) if lift_only else (122, 0.75, 1.12)
    gamma = float(np.clip(np.log(target / 255) / np.log(min(250.0, max(60.0, g)) / 255), min_gamma, max_gamma))
    return np.clip(255 * (np.arange(256) / 255.0) ** gamma, 0, 255).astype(np.uint8)


def zoom(im, z: float, cx: float, cy: float, out=None):
    import cv2

    h, w = im.shape[:2]
    if z <= 1.0005:
        return im
    x = min(max(cx * w - w / z / 2, 0), w - w / z)
    y = min(max(cy * h - h / z / 2, 0), h - h / z)
    return cv2.warpAffine(im, np.float32([[z, 0, -x * z], [0, z, -y * z]]), (w, h), dst=out, flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def finished_frames(item, path, ffmpeg, ffprobe, n, w, h, fps):
    import cv2

    table = None
    lut, blur, sharp, zoomed = (np.empty((h, w, 3), np.uint8) for _ in range(4))
    for k, im in enumerate(frames(item, path, ffmpeg, ffprobe, n, w, h, fps)):
        if im is None:
            raise RuntimeError(f"no frames in {path} at {item.in_ms} ms")
        if item.live or item.lift_shadows:
            table = level(im, lift_only=not item.live) if table is None else table
            im = cv2.LUT(im, table, dst=lut)
        cv2.GaussianBlur(im, (0, 0), 1.6 if item.live else 1.2, dst=blur)
        im = cv2.addWeighted(im, 1.18, blur, -0.18, 0, dst=sharp)
        z0, z1 = item.zoom
        z = z0 + (z1 - z0) * ease(k / max(1, n - 1))
        if item.punch and k / fps < 0.16:
            z *= 1 + 0.10 * (1 - ease(k / fps / 0.16))
        im = zoom(im, z, *item.focus, out=zoomed)
        ms = k * 1000 / fps
        window = next((w for w in item.focus_windows if w.start_ms <= ms < w.end_ms), None)
        if window:
            yield frame_effect(im, window.box, (ms - window.start_ms) / 1000, (window.end_ms - ms) / 1000, "spotlight")
        elif item.frame:
            yield frame_effect(im, item.frame, k / fps, (n - 1 - k) / fps, item.frame_style)
        else:
            yield im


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
        x = _pcm(ffmpeg, path_of(r["asset"]), r["in"] - lead, r["out"] - r["in"] + lead + half, VOICE_AF if r["live"] else VOICEOVER_AF)
        clips.append((r, lead, x))
    def level_group(r):  # her lines: one level each (the room and her distance change); a voice-over: one
        return r["line"] if r["live"] else "voice"  # level for the whole video, or the volume jumps between lines

    for line in {level_group(r) for r, _, _ in clips}:
        xs = [x for r, _, x in clips if level_group(r) == line]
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
    joins = []  # where one piece meets the next head on: the room's music jumps there, so it dips
    for r, nxt in zip(runs, runs[1:]):
        end = r["at"] + r["out"] - r["in"]
        if nxt["at"] - end > JOIN_MS:  # a pause put in between two lines (finish.breathe): the room, not a hole
            room_fill(out, end, nxt["at"], vad)
        else:
            joins.append(nxt["at"])
    out = out[:int(total_ms * SR / 1000)]
    return quiet_between(out, vad, joins)


ROOM_LOOK_MS = 1500  # where the room's sound is taken from: this much on either side of the pause
ROOM_PIECE_MS = 60
ROOM_FADE_MS = 25
ROOM_SHARE = 0.5  # of the pieces around where nobody speaks, this share is quieter than the one used
ROOM_VOICE = 0.3  # speech probability under which nobody speaks
ROOM_UNDER_DB = 6.0  # the fill is at least this much under the loud pieces around (her voice)


def room_fill(out: np.ndarray, start_ms: int, end_ms: int, vad=None) -> None:
    """Fill [start_ms, end_ms) of `out` (in place) with the room's sound: a ROOM_PIECE_MS piece from around it where
    nobody speaks (`vad`: speech probability per 32 ms of 16 kHz samples), played forwards and backwards in turn (no
    click where the copies meet), faded in and out over the pieces' own fades on either side."""
    piece, fade = ROOM_PIECE_MS * SR // 1000, ROOM_FADE_MS * SR // 1000
    a, b = int(start_ms * SR / 1000), min(len(out), int(end_ms * SR / 1000))
    if b <= a:
        return
    hop, look = piece // 4, ROOM_LOOK_MS * SR // 1000
    lo0, hi0 = max(0, a - look - fade), min(len(out), b + look)
    spots = [k for k in range(lo0, max(lo0, a - piece), hop)] + [k for k in range(b, hi0 - piece, hop)]
    if not spots:
        return
    share = ROOM_SHARE
    if vad is not None:  # only where nobody speaks: the room's level between words, never a soft syllable
        span = out[lo0:hi0]
        v = vad(np.interp(np.arange(0, len(span), SR / 16000), np.arange(len(span)), span).astype(np.float32))
        if v is not None and len(v):
            step = SR * 32 // 1000

            def silent(k):
                i, j = (k - lo0) // step, (k - lo0 + piece) // step + 1
                return len(v[i:j]) > 0 and float(np.max(v[i:j])) < ROOM_VOICE
            quiet = [k for k in spots if silent(k)]
            # nowhere silent around (she talks on on both sides): the quietest piece, never the middle one, which
            # was her voice, looped into a syllable heard as 「谢谢」 (寒屿清川's first pause, 2026-12-04)
            share = ROOM_SHARE if quiet else 0.0
            spots = quiet or spots
    # the room as it usually sounds between her words: the quietest piece was near silence, and the pause a hole in
    # the sound (-25..-33 dB under her voice where the editors' pauses are -3..-8 dB, 2026-12-03)
    power = sorted(spots, key=lambda k: float(np.mean(out[k:k + piece] ** 2)))
    k = power[int(len(power) * share)]
    bit = out[k:k + piece].copy()
    voice = float(np.mean(out[power[int(len(power) * 0.9)]:power[int(len(power) * 0.9)] + piece] ** 2))
    # whatever was found stays under her voice; a piece that may be her (nowhere silent) well under it
    most = voice * 10 ** (-ROOM_UNDER_DB * (1 if share else 2) / 10)
    have = float(np.mean(bit ** 2))
    if have > most > 0:
        bit *= float(np.sqrt(most / have))
    n = b - a + 2 * fade
    tiled = np.concatenate([bit if i % 2 == 0 else bit[::-1] for i in range(n // piece + 1)])[:n]
    ramp = np.sin(np.linspace(0, np.pi / 2, fade, dtype=np.float32))
    tiled[:fade] *= ramp
    tiled[-fade:] *= ramp[::-1]
    lo = a - fade
    if lo < 0:
        tiled, lo = tiled[-lo:], 0
    hi = min(len(out), lo + len(tiled))
    out[lo:hi] += tiled[:hi - lo]


def at_tempo(x: np.ndarray, s: float, ffmpeg: str, total_ms: int) -> np.ndarray:
    """The voice `s` times faster at the same pitch."""
    if s != 1:
        raw = subprocess.run([ffmpeg, "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af",
                              f"rubberband=tempo={s}:pitchq=quality:channels=together", "-f", "f32le", "-"],
                             input=x.astype(np.float32).tobytes(), capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32)
    n = int(total_ms * SR / 1000)
    return np.pad(x, (0, max(0, n - len(x))))[:n].astype(np.float32)


BETWEEN = 0.75  # what is left of the room between words (-2.5 dB): the shop's editors keep it running, 3-8 dB under
# her voice (2026-12-03, three of their videos measured); at 0.35 (-9 dB) every pause was a hole in the sound, and the
# video sounded cut up, her softest endings with it (the 巾 of 小围巾)
AT_JOIN = 0.4  # at a join the room's music jumps: only there it dips, for JOIN_DIP_MS either side
JOIN_DIP_MS = 150


def quiet_between(x: np.ndarray, vad, joins_ms: list[int] | None = None) -> np.ndarray:
    """The room's sound a little lower between words, and lower only around the joins, where its music would jump
    and give the cut away. Her words themselves are not touched."""
    from ..audio_cut import gate

    v = vad(np.interp(np.arange(0, len(x), SR / 16000), np.arange(len(x)), x).astype(np.float32))
    if v is None or not len(v):
        return x
    floor = np.full(len(x), BETWEEN, np.float32)
    ramp = JOIN_DIP_MS * SR // 1000
    for at in joins_ms or []:
        c = int(at * SR / 1000)
        a, b = max(0, c - 2 * ramp), min(len(x), c + 2 * ramp)
        if b <= a:
            continue
        t = np.abs(np.arange(a, b) - c) / ramp  # 0 at the join, 1 at JOIN_DIP_MS, 2 at the dip's ends
        dip = AT_JOIN + (BETWEEN - AT_JOIN) * np.clip(t - 1, 0, 1)
        floor[a:b] = np.minimum(floor[a:b], dip.astype(np.float32))
    return x * (floor + (1 - floor) * gate(v, len(x), SR))


# ---- text -----------------------------------------------------------------------------------------

EDGE = "&H2E3A33&"


def _ts(ms: int) -> str:
    c = max(0, round(ms / 10))
    return f"{c // 360000}:{c // 6000 % 60:02d}:{c // 100 % 60:02d}.{c % 100:02d}"


def _safe(text: str) -> str:
    return text.replace("\\", "").replace("{", "").replace("}", "").replace("\n", " ")


TITLE_LOOK = {  # no boxes; each with its own weight and way in
    "slant": r"\i1\bord3\shad2\fad(0,180)\fscx104\fscy104\t(0,260,\fscx100\fscy100)",
    "bold": r"\b1\bord5\shad0\fad(60,180)\fscx118\fscy118\t(0,160,\fscx100\fscy100)",
    "stack": r"\b1\bord4\shad1\fad(120,180)",
    "wide": r"\b1\bord2\shad2\fsp10\fad(220,220)",
}
LOOK = {"title": r"\i1\bord3\shad2\fad(0,180)\fscx104\fscy104\t(0,260,\fscx100\fscy100)",
        "subtitle": r"\i1\bord2\shad2\fad(0,180)", "note": r"\bord2\shad1\fad(80,80)",
        "number": r"\bord3\shad2\fscx60\fscy60\t(0,120,\fscx108\fscy108)\t(120,200,\fscx100\fscy100)\fad(60,80)"}
LOOK["label"] = LOOK["number"]


HOST_FONT = "KaiTi"  # brush script, as the editors' tag (a plain bold sans read stiff, 2026-12-03); ships with Windows
HOST_BANDS = ("&HA466F5&", "&HC99AFA&", "&HF0E2FE&")  # #F566A4 → #FA9AC9 → #FEE2F0 top to bottom (BGR): pink into white
EDITORIAL_INK = r"\1c&HE7F4FF&\3c&H352D26&"


def _circle(r: int) -> str:
    k = 0.5523 * r
    return (f"m {r} 0 b {r + k:.1f} 0 {2 * r} {r - k:.1f} {2 * r} {r} b {2 * r} {r + k:.1f} {r + k:.1f} {2 * r} {r} {2 * r} "
            f"b {r - k:.1f} {2 * r} 0 {r + k:.1f} 0 {r} b 0 {r - k:.1f} {r - k:.1f} 0 {r} 0")


def host_lines(o, ts) -> list[str]:
    """The anchor's tag: her figure and name over her height/weight in brush script, filled pink fading to white (three
    clipped bands of the same text), a white edge with a soft glow, and a round badge with a pink check before it."""
    name, _, numbers = o.text.partition("\n")
    a, b = ts(o.start_ms), ts(o.end_ms)
    if o.look == "editorial":
        name_style = rf"\an7\pos({o.x},{o.y})\fnSimSun\fs{o.size}\bord2\shad0\fad(240,0)"
        number_style = (rf"\an7\pos({o.x},{o.y + o.size + 10})\fnTimes New Roman\i1"
                        rf"\fs{round(o.size * 0.66)}\fsp3\bord1.5\shad0\fad(240,0)")
        return [rf"Dialogue: 7,{a},{b},D,,0,0,0,,{{{style}{EDITORIAL_INK}\3a&H55&}}{_safe(text)}"
                for text, style in ((name, name_style), (numbers, number_style)) if text]
    out = []
    for text, y, size in ((name, o.y, o.size), (numbers, o.y + int(o.size * 1.1), int(o.size * 0.9))):
        base = rf"\an9\pos({o.x},{y})\fn{HOST_FONT}\fs{size}\b1\fad(300,0)"
        out.append(rf"Dialogue: 5,{a},{b},D,,0,0,0,,{{{base}\1a&HFF&\3c&HFFFFFF&\3a&H50&\bord8\blur7}}{_safe(text)}")
        out.append(rf"Dialogue: 6,{a},{b},D,,0,0,0,,{{{base}\1c&HFFFFFF&\3c&HFFFFFF&\bord3\blur0.6}}{_safe(text)}")
        for k, color in enumerate(HOST_BANDS):
            top, bottom = y + k * size // 3, y + (k + 1) * size // 3 + 1
            out.append(rf"Dialogue: 7,{a},{b},D,,0,0,0,,{{{base}\1c{color}\bord0\shad0\clip(0,{top},1080,{bottom})}}"
                       + _safe(text))
    r = o.size // 2  # the badge, left of the name (brush script runs about 0.95 of its size a character)
    x = o.x - int(o.size * 0.95 * len(name)) - 2 * r - 12
    out.append(rf"Dialogue: 6,{a},{b},D,,0,0,0,,{{\an7\pos({x},{o.y + 4})\p1\1c&HFFFFFF&\bord2\3c{HOST_BANDS[2]}\blur1"
               rf"\fad(300,0)}}{_circle(r)}")
    out.append(rf"Dialogue: 7,{a},{b},D,,0,0,0,,{{\an5\pos({x + r},{o.y + 4 + r})\fs{int(o.size * 0.8)}\b1"
               rf"\1c{HOST_BANDS[0]}\bord0\fad(300,0)}}✔")
    return out




def daisy_png(path, size: int = 88) -> None:
    """The small smiling daisy that walks along the bottom of the shop's videos: six white petals, a yellow middle,
    two eyes and a smile. Drawn here (no image library on the workstation), four times over and averaged for soft
    edges, written as an RGBA PNG by ffmpeg."""
    import math
    import subprocess

    from . import pilot

    k = 4
    n = size * k
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / k
    c = size / 2

    def disc(x, y, r):
        return ((xx - x) ** 2 + (yy - y) ** 2) <= r * r

    rgb = np.zeros((n, n, 3), np.float32)
    alpha = np.zeros((n, n), np.float32)

    def paint(mask, color, a=1.0):
        rgb[mask] = color
        alpha[mask] = np.maximum(alpha[mask], a)

    petal_r, ring = size * 0.2, size * 0.25
    shadow = np.zeros((n, n), bool)
    for i in range(6):
        t = math.pi / 2 + i * math.pi / 3
        shadow |= disc(c + ring * math.cos(t), c + ring * math.sin(t) + size * 0.03, petal_r + size * 0.02)
    paint(shadow, (0.86, 0.82, 0.78), 0.55)  # a soft edge, so it reads on a white floor
    for i in range(6):
        t = math.pi / 2 + i * math.pi / 3
        paint(disc(c + ring * math.cos(t), c + ring * math.sin(t), petal_r), (1.0, 1.0, 1.0))
    paint(disc(c, c, size * 0.19), (1.0, 0.80, 0.18))
    eye = size * 0.028
    paint(disc(c - size * 0.065, c - size * 0.02, eye), (0.25, 0.16, 0.10))
    paint(disc(c + size * 0.065, c - size * 0.02, eye), (0.25, 0.16, 0.10))
    smile = (((xx - c) ** 2 + (yy - c - size * 0.01) ** 2) <= (size * 0.085) ** 2) & (
        ((xx - c) ** 2 + (yy - c - size * 0.01) ** 2) >= (size * 0.06) ** 2) & (yy > c + size * 0.035)
    paint(smile, (0.25, 0.16, 0.10))
    paint(disc(c - size * 0.11, c + size * 0.04, size * 0.025), (1.0, 0.62, 0.55), 0.8)  # cheeks
    paint(disc(c + size * 0.11, c + size * 0.04, size * 0.025), (1.0, 0.62, 0.55), 0.8)
    rgba = np.dstack([rgb * alpha[..., None], alpha]).reshape(size, k, size, k, 4).mean(axis=(1, 3))
    rgba[..., :3] /= np.maximum(rgba[..., 3:], 1e-6)  # back from premultiplied
    raw = (np.clip(rgba, 0, 1) * 255).astype(np.uint8).tobytes()
    subprocess.run([pilot.common.ffmpeg_bin(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
                    "-s", f"{size}x{size}", "-i", "-", "-frames:v", "1", str(path)], input=raw, check=True)


def mascot_overlay(timeline, total_s: float) -> str | None:
    """The ffmpeg overlay expression for the progress daisy, or None without one: from the left edge to the right
    over the whole video (a progress bar without the bar), bobbing a little as it goes."""
    o = next((o for o in timeline.overlays if o.kind == "progress"), None)
    if o is None or total_s <= 0:
        return None
    left, right = o.x - o.size, 1080 - o.x - o.size  # its centre goes from x to 1080 - x (the image is 2 x size)
    return (f"overlay=x='{left}+({right - left})*min(t/{total_s:.3f},1)':"
            f"y='{o.y - o.size}+5*sin(2*PI*t*1.6)':eval=frame:format=auto")


PRODUCT_SPEC = re.compile(
    r"充[绒容]量|克重|尺码|码数|号型|面料|材质|填充[物料]?|含绒量|绒子含量|"
    r"(?:[白灰]?[鸭鹅][绒茸]|[狐狸兔貉羊水貂]+毛|羊绒|涤纶|聚酯纤维|锦纶|氨纶|纯棉|桑蚕丝)|"
    r"到手价|直播价|券后|原价|售价|价格|[¥￥]|"
    r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万]+)\s*(?:克|斤|元|块钱|码|厘米|cm)|"
    r"\d+(?:\.\d+)?\s*(?:%|％)|(?<![A-Za-z])(?:XS|S|M|L|X{1,4}L)\s*[码号]",
    re.IGNORECASE,
)


def display_caption(text: str, hide_specs: bool) -> str:
    """Keep visual descriptions while leaving exact specs in the audio."""
    text = text.strip("，,。 ")
    if not hide_specs:
        return text
    text = re.sub(r"(?:狐狸|兔|貉|羊|水貂)毛(?=领)", "毛", text)
    if PRODUCT_SPEC.search(text):
        return ""
    return text


def ass(timeline, font: str = "Microsoft YaHei") -> str:
    lines = []

    def put(layer, a, b, tags, text):
        lines.append(f"Dialogue: {layer},{_ts(a)},{_ts(b)},D,,0,0,0,,{{{tags}}}{_safe(text)}")

    for c in timeline.captions:
        text = display_caption(c.text, timeline.hide_product_specs)
        if not text:
            continue
        size = min(66, 960 // max(1, len(said(text))))
        pos = rf"\an5\pos(540,{1462 if c.position == 'bottom' else 330})\fs{size}\fad(90,60)"
        # a soft shadow underneath, then white text with a thin dark edge: it reads on white trousers too
        put(2, c.start_ms, c.end_ms, rf"{pos}\bord7\blur9\shad0\1a&HFF&\3c&H000000&\3a&H70&", text)
        put(3, c.start_ms, c.end_ms, rf"{pos}\bord3\blur0.8\shad0\1c&HFFFFFF&\3c{EDGE}", text)
    for o in timeline.overlays:
        if timeline.hide_product_specs and o.kind != "host" and (
            o.kind == "number" or PRODUCT_SPEC.search(o.text)
        ):
            continue
        if o.kind == "progress":  # drawn by the renderer (mascot_overlay)
            continue
        if o.kind == "host":  # 「大骨架科科」 over 「168/110」 in the top corner, as the shop's editors set it
            for line in host_lines(o, _ts):
                lines.append(line)
            continue
        if o.kind == "watermark":
            put(4, o.start_ms, o.end_ms,
                rf"\an7\pos({o.x},{o.y})\fs{o.size}\fsp4\1a&H70&\bord1\3a&H90&\shad0", o.text)
            continue
        if o.kind == "swatch":
            if re.fullmatch(r"#[0-9A-Fa-f]{6}", o.accent):
                red, green, blue = o.accent[1:3], o.accent[3:5], o.accent[5:7]
                radius = o.size // 2
                put(6, o.start_ms, o.end_ms,
                    rf"\an7\pos({o.x - radius},{o.y - radius})\p1\1c&H{blue}{green}{red}&"
                    r"\3c&HF5F5F5&\bord3\shad1\fad(160,170)", _circle(radius))
                put(7, o.start_ms, o.end_ms,
                    rf"\an8\pos({o.x},{o.y + radius + 16})\fnSimSun\fs38\bord2\shad1"
                    rf"\fad(160,170){EDITORIAL_INK}", o.text)
            continue
        if o.kind == "sticker":
            if o.look == "editorial":
                a, b, x, y = o.start_ms, o.end_ms, o.x, o.y
                put(8, a, b, rf"\an7\move({x},{y + 9},{x},{y},0,180)\fad(150,170)\fs{o.size}\fsp4"
                    rf"\bord2\shad1{EDITORIAL_INK}\3a&H55&", o.text)
                put(8, a, b, rf"\an7\pos({x},{y + o.size + 15})\fad(150,170)\bord0\shad0\p1"
                    rf"\fscx0\t(30,300,\fscx100){EDITORIAL_INK}", "m 0 0 l 123 0 123 3 0 3")
                put(8, a, b, rf"\an7\pos({x},{y - 26})\fad(150,170)\bord0\shad0\p1{EDITORIAL_INK}",
                    "m 8 0 l 10 6 16 8 10 10 8 16 6 10 0 8 6 6")
                continue
            width, height, radius = o.size * len(o.text) + 44, o.size + 26, 17
            x, y = o.x - width // 2, o.y - height // 2
            shape = (f"m {radius} 0 l {width-radius} 0 b {width} 0 {width} 0 {width} {radius} "
                     f"l {width} {height-radius} b {width} {height} {width} {height} {width-radius} {height} "
                     f"l {radius} {height} b 0 {height} 0 {height} 0 {height-radius} "
                     f"l 0 {radius} b 0 0 0 0 {radius} 0")
            put(5, o.start_ms, o.end_ms,
                rf"\an7\pos({x},{y})\p1\bord0\shad0\1c&HEDDFCE&\1a&H16&\fad(120,150)", shape)
            put(6, o.start_ms, o.end_ms,
                rf"\an5\pos({o.x},{o.y})\fs{o.size}\1c&H44362E&\bord0\shad0\fad(120,150)", o.text)
            continue
        if o.kind == "title":
            text = o.text
            if o.accent and o.accent in text:
                a, b = text.split(o.accent, 1)
                mark = "\\1c&HA6E4FF&" + ("\\fscx112\\fscy112" if o.look == "bold" else "")
                text = f"{_safe(a)}{{{mark}}}{_safe(o.accent)}{{\\1c&HFFFFFF&\\fscx100\\fscy100}}{_safe(b)}"
            else:
                text = _safe(text)
            look = TITLE_LOOK.get(o.look, TITLE_LOOK["slant"])
            base = rf"\an5\pos({o.x},{o.y})\fs{o.size}"
            lines.append(f"Dialogue: 5,{_ts(o.start_ms)},{_ts(o.end_ms)},D,,0,0,0,,{{{base}\\bord8\\blur10\\1a&HFF&\\3c&H000000&\\3a&H60&\\fad(0,180)}}{_safe(o.text)}")
            lines.append(f"Dialogue: 6,{_ts(o.start_ms)},{_ts(o.end_ms)},D,,0,0,0,,{{{base}\\1c&HFFFFFF&\\3c&H2E3A33&{look}}}{text}")
            continue
        put(6, o.start_ms, o.end_ms, rf"\an5\pos({o.x},{o.y})\fs{o.size}\1c&HFFFFFF&\3c&H3A4A42&{LOOK[o.kind]}", o.text)
    if card := timeline.end_card:
        y = 700
        for n, text in enumerate(card.lines):
            if timeline.hide_product_specs and PRODUCT_SPEC.search(text):
                continue
            put(6, card.start_ms, card.end_ms, rf"\an5\pos(540,{y})\fs{68 if n else 110}\bord4\shad2\3c&H3A4A42&\fad(200,0)", text)
            y += 110 if n else 160
    return ("[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 2\n"
            "ScaledBorderAndShadow: yes\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, "
            "SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, "
            "Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: D,{font},60,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            + "\n".join(lines) + "\n")
