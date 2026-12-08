"""The video's cover: the picture a viewer sees in the feed before it plays, saved next to it as cover_v<n>.jpg.

The shop's editors open every video on one (2026-12-04, all three reference edits): her full length in the piece, inside a
white frame, the product's name as the title. In their file it is the first 0.05-0.3 s; here it is a separate picture to
set as the cover when publishing, so the video itself never opens on a flash (the opening flicker the user turned down,
2026-12-03). The picture is her opening shot (plan.try_on_opening: the product worn, full length when there is one).
"""
import subprocess
import tempfile
from pathlib import Path

W, H = 1080, 1920
BORDER = 48  # white frame round the picture
TITLE_SIZE = 104
FONTS = [Path(__file__).resolve().parents[2] / "assets" / "fonts" / "title.ttf",  # the chosen title font, once installed
         Path("C:/Windows/Fonts/msyhbd.ttc")]


def _font() -> Path | None:
    return next((f for f in FONTS if f.exists()), None)


def make_cover(ffmpeg: str, source: Path, at_ms: int, title: str, out: Path) -> Path:
    """The cover from the source video at `at_ms` (filled to 9:16), framed in white, `title` at the top left."""
    inner_w = W - 2 * BORDER
    inner_h = inner_w * H // W
    top = (H - inner_h) // 2
    with tempfile.TemporaryDirectory() as tmp:
        text = Path(tmp) / "title.txt"
        text.write_text(title, encoding="utf-8")
        vf = (f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},scale={inner_w}:{inner_h},"
              f"pad={W}:{H}:{BORDER}:{top}:white")
        font = _font()
        if font and title:
            fontfile = font.as_posix().replace(":", "\\:")
            vf += (f",drawtext=fontfile='{fontfile}':textfile='title.txt':fontsize={TITLE_SIZE}:fontcolor=white"
                   f":borderw=3:bordercolor=0x00000055:shadowx=0:shadowy=4:shadowcolor=0x00000066"
                   f":x={BORDER + 56}:y={top + 120}")
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, "-v", "error", "-y", "-ss", f"{at_ms / 1000:.3f}", "-i", str(source), "-frames:v", "1",
                        "-vf", vf, "-q:v", "2", str(out.resolve())], check=True, cwd=tmp,
                       capture_output=True, stdin=subprocess.DEVNULL)
    return out


COVER_GROUND = (246, 244, 241)  # BGR: a warm off-white, as the editors' covers
FIGURE_HEIGHT = 1620  # her head just under the title


def figure_cover(ffmpeg: str, source: Path, cut, title: str, out: Path) -> Path | None:
    """The editors' cover: her whole figure cut out (the outfit sticker's moment, workers/cutout.still) large on a light
    ground, with the dashed white line round her and the product's name at the top. None when no clean figure is found
    (the framed still of make_cover is used then)."""
    import cv2
    import numpy as np

    from .cutout import NoCutout, still

    big = cut.model_copy(update={"height": FIGURE_HEIGHT, "x": W // 2, "bottom": H - 30})
    try:
        pieces, (x, y) = still(big, source, ffmpeg)
    except NoCutout:
        return None
    pic, alpha = pieces[0]
    canvas = np.full((H, W, 3), COVER_GROUND, np.uint8)
    h, w = alpha.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x][..., None]
    canvas[y0:y1, x0:x1] = (canvas[y0:y1, x0:x1] * (1 - a) + pic[y0 - y:y1 - y, x0 - x:x1 - x] * a).astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / "figure.png"
        plain.write_bytes(cv2.imencode(".png", canvas)[1].tobytes())
        text = Path(tmp) / "title.txt"
        text.write_text(title, encoding="utf-8")
        font = _font()
        vf = "null"
        if font and title:
            fontfile = font.as_posix().replace(":", "\\:")
            vf = (f"drawtext=fontfile='{fontfile}':textfile='title.txt':fontsize={TITLE_SIZE}:fontcolor=0x3a3330"
                  f":x=(w-text_w)/2:y=130")
        subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(plain), "-vf", vf, "-q:v", "2", str(out.resolve())],
                       check=True, cwd=tmp, capture_output=True, stdin=subprocess.DEVNULL)
    return out
