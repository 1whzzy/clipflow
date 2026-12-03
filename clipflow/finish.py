"""The house editing style, applied to every video (approved 2026-11-30: pilot/edits/人间晚秋).

`make_timeline` says what is heard and shown; this says how it is finished: her pauses tightened, captions
on her words one phrase at a time (no box behind them), a slow push or pull on every picture, a size
change where two pictures of her meet, replay pictures made smooth, an opening title, the fabric's
percentages as they are said. No black-and-white, no boxes (2026-11-30 review).

Pure functions of the timeline and what was measured (pauses, word times, where her face is). The pixels
and samples are in workers/finish_render.py.
"""
import re

from .agents.captions import splits_phrase
from .contracts import AudioItem, Overlay, Product, Timeline, VideoItem

KEEP_PAUSE_MS = 180  # what is left of a pause between two phrases
TIGHTEN_FROM_MS = 700  # pauses at least this long are tightened
ON_LIPS_FROM_MS = 700  # while her lips are in view, only these: a cut there shows
LONG_PAUSE_MS = 900
WORTH_A_CUT_MS = 900
EDGE_MS = 250  # a bit of her picture this short at a cut is absorbed by its neighbour
TAIL_MS = 350  # after the last word
MIN_CUE_MS = 420
PUNCHES = 3
AT_PHRASE_MS = 250  # how far from a pause a caption may start and still be what the pause is for


def _len(v) -> int:
    return v.out_ms - v.in_ms


def _synced(v: VideoItem, a: AudioItem) -> bool:
    """The picture is the moment the words were said."""
    return (a.kind == "live" and v.asset_id == a.asset_id and abs((v.in_ms - v.at_ms) - (a.in_ms - a.at_ms)) <= 20
            and v.at_ms < a.at_ms + _len(a) and a.at_ms < v.at_ms + _len(v))


# ---- pauses ---------------------------------------------------------------------------------------

def _runs(audio: list[AudioItem]) -> list[list[int]]:
    """[in, out, at, asset] of her voice where it runs on unbroken (a line is one audio item per picture)."""
    out: list[list] = []
    for a in sorted((a for a in audio if a.kind == "live"), key=lambda a: a.at_ms):
        r = out[-1] if out else None
        if r and r[3] == a.asset_id and abs(r[1] - a.in_ms) <= 2 and abs(r[2] + r[1] - r[0] - a.at_ms) <= 2:
            r[1] = a.out_ms
        else:
            out.append([a.in_ms, a.out_ms, a.at_ms, a.asset_id])
    return out


EARLY_MS = 120  # the recognizer may put a character this much before the voice returns


def between_phrases(pause: tuple[int, int], chars: list[tuple[int, bool]]) -> bool:
    """Is this pause (source ms) between two phrases? `chars`: (when each character of the line is said, whether a
    phrase starts with it). The character after the pause is the first one said from the pause on; she pauses inside
    words too (「一点捏…褶」, 2026-12-01), and there nothing may be cut."""
    after = next((first for at, first in chars if at >= pause[0] - EARLY_MS), None)
    late = next((at for at, _ in chars if at >= pause[0] - EARLY_MS), None)
    return bool(after) and late <= pause[1] + 250


def cuts_for(tl: Timeline, pauses, chars: dict | None = None) -> list[tuple[int, int]]:
    """[(from, to)] on the timeline to take out: the middle of her longer pauses. `pauses(asset, in, out)`
    → [(start, end)] in the source, from the voice model. `chars`: {(asset, start, end) of a line in the source:
    its characters as for between_phrases}; a line that isn't there is left as spoken."""
    cuts = []
    for start, end, at, asset in _runs(tl.audio):
        try:
            found = pauses(asset, start, end)
        except Exception:  # noqa: BLE001  not measured: left as spoken
            continue
        for s, e in found:
            if s <= start + 20 or e >= end - 20:  # the quote's own edges were placed by cut_points
                continue
            x, y = at + s - start, at + e - start
            # only between phrases: a pause inside one is how she says it (2026-11-30 review)
            line = next((v for (k, a, b), v in (chars or {}).items() if k == asset and a - 50 <= s and e <= b + 50), None)
            if chars is not None and (line is None or not between_phrases((s, e), line)):
                continue
            if not any(x - AT_PHRASE_MS <= c.start_ms <= y + AT_PHRASE_MS for c in tl.captions):
                continue
            on_lips = any(v.at_ms + EDGE_MS < x and y < v.at_ms + _len(v) - EDGE_MS
                          and any(_synced(v, a) for a in tl.audio) for v in tl.video)
            if on_lips and e - s < LONG_PAUSE_MS and any(
                    v.at_ms <= x and y <= v.at_ms + _len(v) and min(x - v.at_ms, v.at_ms + _len(v) - y) < WORTH_A_CUT_MS
                    for v in tl.video):  # it would leave a flash of her on one side
                continue
            if e - s >= (ON_LIPS_FROM_MS if on_lips else TIGHTEN_FROM_MS):
                cuts.append((x + KEEP_PAUSE_MS // 2, y - KEEP_PAUSE_MS + KEEP_PAUSE_MS // 2))
    return sorted(cuts)


def tighten(tl: Timeline, cuts: list[tuple[int, int]]) -> Timeline:
    """Take `cuts` (sorted, apart) out of the whole timeline. Her picture is split where a cut falls in
    it; a picture playing under her voice just gets shorter; captions move along."""
    if not cuts:
        return tl

    def f(t: int) -> int:
        return t - sum(max(0, min(t, y) - x) for x, y in cuts if x < t)

    def pieces(start: int, end: int) -> list[tuple[int, int]]:
        out, at = [], start
        for x, y in cuts:
            if y <= start or x >= end:
                continue
            if x > at:
                out.append((at, x))
            at = max(at, y)
        if at < end:
            out.append((at, end))
        return out

    audio = []
    for a in tl.audio:
        ps = pieces(a.at_ms, a.at_ms + _len(a))
        audio += [a.model_copy(update={"in_ms": a.in_ms + s - a.at_ms, "out_ms": a.in_ms + e - a.at_ms, "at_ms": f(s),
                                       "fade_in": a.fade_in and k == 0, "fade_out": a.fade_out and k == len(ps) - 1})
                  for k, (s, e) in enumerate(ps)]
    video = []
    for v in tl.video:
        s0, e0 = v.at_ms, v.at_ms + _len(v)
        if f(e0) <= f(s0):
            continue
        if not any(_synced(v, a) for a in tl.audio):
            video.append(v.model_copy(update={"at_ms": f(s0), "out_ms": v.in_ms + f(e0) - f(s0)}))
            continue
        kept = [[f(s), f(e), v.in_ms + s - s0] for s, e in pieces(s0, e0)]  # [start, end, source]
        while len(kept) > 1 and min(b - a for a, b, _ in kept) < EDGE_MS:  # a sliver joins its longer neighbour
            k = min(range(len(kept)), key=lambda i: kept[i][1] - kept[i][0])
            near = [n for n in (k - 1, k + 1) if 0 <= n < len(kept)]
            n = max(near, key=lambda i: kept[i][1] - kept[i][0])
            a, b = min(kept[k][0], kept[n][0]), max(kept[k][1], kept[n][1])
            kept[n] = [a, b, max(0, kept[n][2] - (kept[n][0] - a))]
            kept.pop(k)
        video += [v.model_copy(update={"at_ms": a, "in_ms": i, "out_ms": i + b - a}) for a, b, i in kept]
    captions = [c.model_copy(update={"start_ms": f(c.start_ms), "end_ms": f(c.end_ms)}) for c in tl.captions
                if f(c.end_ms) > f(c.start_ms)]
    return tl.model_copy(update={"video": video, "audio": audio, "captions": captions})


# ---- captions -------------------------------------------------------------------------------------

PUNCT = re.compile(r"[\s，。！？、,.!?；;：:“”\"'…~～]")


def said(text: str) -> str:
    """The characters that are said (the point of a decimal stays, as one character)."""
    return PUNCT.sub("", re.sub(r"(?<=\d)\.(?=\d)", "点", text))


def cue_times(cues: list[str], words: list[tuple[str, int, int]], duration: int) -> list[tuple[str, int, int]]:
    """The captions of one line, each on from its first word until the next one's first word. `words`:
    (word, start, end) from the start of the line. A corrected caption has as many characters as the
    words; one that doesn't is spread over them in proportion."""
    starts_at = []  # when each spoken character starts
    for w, a, b in words:
        w = said(w)
        starts_at += [a + (b - a) * k // len(w) for k in range(len(w))]
    lengths = [len(said(c)) for c in cues]
    total = sum(lengths)
    if not starts_at or not total:
        return []
    edges, n = [0], 0
    for length in lengths[:-1]:
        n += length
        t = starts_at[min(len(starts_at) - 1, round(n * len(starts_at) / total))] - 40
        edges.append(min(duration, max(edges[-1], t)))
    edges.append(duration)
    for k in range(1, len(edges) - 1):  # the recognizer's times bunch up now and then: no caption flashes by
        if edges[k] - edges[k - 1] < MIN_CUE_MS and edges[k + 1] - edges[k - 1] >= 2 * MIN_CUE_MS:
            edges[k] = edges[k - 1] + MIN_CUE_MS
    for k in range(len(edges) - 2, 0, -1):
        if edges[k + 1] - edges[k] < MIN_CUE_MS and edges[k + 1] - edges[k - 1] >= 2 * MIN_CUE_MS:
            edges[k] = edges[k + 1] - MIN_CUE_MS
    return [(c, a, b) for c, a, b in zip(cues, edges, edges[1:]) if b > a]


def cues_from_words(words: list[tuple[str, int, int]], max_chars: int) -> list[str]:
    """Captions broken between words, at the longer pauses, when 字幕校对 gave no breaks (an even split cut
    words in half)."""
    ws = [(w.strip(), a, b) for w, a, b in words if said(w)]
    n = len(ws)
    best: list[tuple[float, int]] = [(0.0, 0)] + [(float("inf"), 0)] * n
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            size = sum(len(said(w)) for w, _, _ in ws[i:j])
            if size > max_chars and i < j - 1:
                break
            gap = ws[j][1] - ws[j - 1][2] if j < n else 1000
            stop = ws[j - 1][0][-1] in "，。！？,.!?；;"
            broken = j < n and splits_phrase("".join(w for w, _, _ in ws[i:j]), ws[j][0])
            cost = best[i][0] + (size - 7) ** 2 / 10 + (4 if size < 3 else 0) + (25 if broken else 0) - (4 if stop else min(4.0, max(0, gap) / 60))
            if cost < best[j][0]:
                best[j] = (cost, i)
    out, j = [], n
    while j > 0:
        i = best[j][1]
        out.append("".join(w for w, _, _ in ws[i:j]).strip("，,。 "))
        j = i
    return out[::-1]


# ---- pictures -------------------------------------------------------------------------------------

def finish_pictures(tl: Timeline, face=None) -> Timeline:
    """Every picture gets a slow push or pull and, for the replay, how it is made smooth. `face(asset, ms)`
    → (x, y, w, h) as shares of the frame, or None: she is framed on it, and never loses the top of her
    head. Where two pictures of her meet, their sizes differ clearly: a cut, not a jump."""
    out: list[VideoItem] = []
    prev_z: float | None = None  # how close the picture before was, when it was her
    shots: list[int] = []
    punches = 0
    live_assets = {a.asset_id for a in tl.audio if a.kind == "live"}
    if face and len(tl.video) > 1:  # half a second each: all at once, then read below
        from concurrent.futures import ThreadPoolExecutor

        asks = [(v.asset_id, v.in_ms + _len(v) // 2) for v in tl.video if v.asset_id in live_assets]
        with ThreadPoolExecutor(max_workers=6) as pool:
            found = dict(zip(asks, pool.map(lambda x: face(*x), asks), strict=True))
        ask = face
        face = lambda asset, at: found[asset, at] if (asset, at) in found else ask(asset, at)  # noqa: E731
    for n, v in enumerate(tl.video):
        replay = v.asset_id in live_assets
        synced = replay and any(_synced(v, a) for a in tl.audio)
        if replay:
            box = face(v.asset_id, v.in_ms + _len(v) // 2) if face else None
            small = box is not None and box[2] < 0.15  # full length: come closer
            base = 1.12 if small else 1.0
            if prev_z is not None and abs(base - prev_z) < 0.12:
                base = prev_z + 0.14 if prev_z < 1.1 else 1.0
            if box is None:
                base = min(base, 1.14)
            z0, z1 = base, base + 0.025
            if n % 3 == 2:
                z0, z1 = z1, z0
            focus, prev_z = _centre(box, max(z0, z1)), z1
        else:
            z0, z1 = (1.0, 1.04) if n % 2 == 0 else (1.04, 1.0)
            focus, prev_z = (0.5, 0.5), None
        new_section = v.shot_seq not in shots
        if new_section:
            shots.append(v.shot_seq)
        punch = new_section and len(shots) > 1 and len(shots) % 2 == 0 and punches < PUNCHES
        punches += punch
        smooth = "none" if not replay else "speed" if v.room_ms and not synced else "interpolate"
        out.append(v.model_copy(update={"zoom": (round(z0, 3), round(z1, 3)), "focus": focus, "punch": punch,
                                        "smooth": smooth, "live": replay}))
    return tl.model_copy(update={"video": out})


# the details a zoom frame is for (docs/EDIT_STUDY.md §三): she names one over a picture of her
DETAILS = ("袖口", "领口", "领子", "翻领", "立领", "毛领", "帽子", "帽檐", "下摆", "口袋", "拉链", "纽扣", "扣子", "腰头",
           "腰带", "抽绳", "肩线", "裤脚", "门襟", "刺绣", "印花", "蕾丝", "开叉", "走线", "面料",
           # necklines and the fabric itself (2026-12-02: 人间晚秋's 89% wool and 连帽 lines got no frame)
           "连帽", "V领", "威领", "圆领", "高领", "绵羊毛", "羊毛", "羊绒", "驼绒", "毛呢", "灯芯绒", "丝绒", "针织")
FRAMES = 2  # at most this many in one video
FRAME_ASKS = 4
MIN_FRAME_MS = 700
MAX_FRAME_ZOOM = 1.6
HELD = 0.35  # how much the detail's two boxes must overlap
CAPTION_TOP = 0.72  # where a caption at the bottom starts, as a share of the height


def detail_frames(tl: Timeline, find, busy=lambda text: False) -> Timeline:
    """Where she names a detail over a picture of her, that part of the picture is held sharp inside a thin white
    frame while the rest blurs. `find([(asset, ms, word, line)])` → [(left, top, right, bottom) as shares of the
    frame, or None] for each. The framed part starts where her phrase starts, so no cut lands inside a phrase. Not on
    a line `busy` says has its own graphic (the fabric's percentages: two graphics on one shot clash, 2026-12-02)."""
    asks = []
    for i, v in enumerate(tl.video):
        if i == 0 or not v.live or v.speed != 1 or v.room_ms or v.frame or (asks and asks[-1][0] >= i - 1):
            continue
        end = v.at_ms + _len(v)
        for c in tl.captions:
            word = next((w for w in DETAILS if w in c.text), None)
            if word and v.at_ms <= c.start_ms < end - MIN_FRAME_MS and not busy(c.text):
                stop = next((d.start_ms for d in tl.captions if d.start_ms >= c.end_ms - 60), end)
                stop = end if end - stop < 500 or stop - c.start_ms < MIN_FRAME_MS else stop
                asks.append((i, c.start_ms, stop, word, c.text))
                break
        if len(asks) == FRAME_ASKS:
            break
    if not asks:
        return tl
    # asked twice, early and late in the framed part: she moves, and a frame left on her skirt after she turned is
    # worse than none (2026-12-02, 下摆)
    boxes = find([(tl.video[i].asset_id, tl.video[i].in_ms + a + (b - a) * k // 4 - tl.video[i].at_ms, w, line)
                  for i, a, b, w, line in asks for k in (1, 3)])
    held = [_held(boxes[2 * n], boxes[2 * n + 1]) for n in range(len(asks))]
    chosen = [(ask, framed) for ask, box in zip(asks, held, strict=True) if (framed := frame_for(box))][:FRAMES]
    video, captions = list(tl.video), list(tl.captions)
    for (i, a, b, _, _), (z, focus, frame) in sorted(chosen, key=lambda x: -x[0][0]):
        v = video[i]
        parts = [v.model_copy(update={"out_ms": v.in_ms + a - v.at_ms})] if a - v.at_ms >= 1 else []
        parts.append(v.model_copy(update={"at_ms": a, "in_ms": v.in_ms + a - v.at_ms, "out_ms": v.in_ms + b - v.at_ms,
                                          "zoom": (z, round(z + 0.01, 3)), "focus": focus, "frame": frame,
                                          "punch": False}))
        if v.at_ms + _len(v) > b:
            parts.append(v.model_copy(update={"at_ms": b, "in_ms": v.in_ms + b - v.at_ms, "punch": False}))
        video[i:i + 1] = parts
        if frame[1] + frame[3] / 2 > CAPTION_TOP:  # a low frame: her words go above it while it is there
            captions = [c.model_copy(update={"position": "top"}) if a <= c.start_ms < b else c for c in captions]
    return tl.model_copy(update={"video": video, "captions": captions})


def _held(one, two) -> tuple[float, float, float, float] | None:
    """Both boxes around the same place (it stayed in view): the two together; else None."""
    if not one or not two:
        return None
    w = min(one[2], two[2]) - max(one[0], two[0])
    h = min(one[3], two[3]) - max(one[1], two[1])
    both = max(0.0, w) * max(0.0, h)
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    if both / (area(one) + area(two) - both) < HELD:
        return None
    return min(one[0], two[0]), min(one[1], two[1]), max(one[2], two[2]), max(one[3], two[3])


def frame_for(box) -> tuple[float, tuple[float, float], tuple[float, float, float, float]] | None:
    """(zoom, focus, the frame on the zoomed picture as centre x, y, width, height) for a detail found at `box`;
    None when it is too small to read or too big to be a detail."""
    if not box:
        return None
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    if w < 0.08 or h < 0.05 or w > 0.75 or h > 0.6:
        return None
    cx, cy = (left + right) / 2, (top + bottom) / 2
    z = max(1.0, min(0.5 / w, 0.45 / h, MAX_FRAME_ZOOM))
    x0 = min(max(cx - 0.5 / z, 0.0), 1 - 1 / z)
    y0 = min(max(cy - 0.5 / z, 0.0), 1 - 1 / z)
    frame = ((cx - x0) * z, (cy - y0) * z, min(w * z + 0.04, 0.9), min(h * z + 0.03, 0.7))
    return round(z, 3), (round(cx, 3), round(cy, 3)), tuple(round(x, 3) for x in frame)


def _centre(box, z: float) -> tuple[float, float]:
    """Where to centre a zoom so that her face stays in the upper part with room above her head."""
    if box is None:
        return 0.5, 0.5
    x, y, w, h = box
    half = 0.5 / z
    top = max(0.0, min(y - 1.1 * h, 1 - 2 * half))
    return round(min(max(x + w / 2, half), 1 - half), 3), round(top + half, 3)


# ---- text over the picture --------------------------------------------------------------------------

COLORS_EN = {"绿": "Green", "黑": "Black", "白": "White", "灰": "Grey", "咖": "Coffee", "驼": "Camel", "蓝": "Blue",
             "粉": "Pink", "米": "Cream", "杏": "Apricot", "红": "Red", "黄": "Yellow", "紫": "Purple", "灰驼": "Taupe",
             "卡其": "Khaki", "棕": "Brown", "燕麦": "Oat", "米白": "Cream", "水洗黑": "Washed Black", "深灰": "Dark Grey"}
CATEGORIES_EN = {"毛呢大衣": "Wool Coat", "大衣": "Coat", "毛呢外套": "Wool Jacket", "西装外套": "Blazer",
                 "鹅绒服": "Goose Down Jacket", "羽绒服": "Down Jacket", "针织衫": "Knitwear", "毛衣": "Sweater",
                 "牛仔裤": "Jeans", "休闲裤": "Trousers", "T恤": "T-Shirt", "衬衫": "Shirt", "外套": "Jacket",
                 "半身裙": "Skirt", "连衣裙": "Dress", "马甲": "Vest"}


def title_lines(product: Product) -> list[str]:
    """The opening title from the product sheet: 「绿色毛呢大衣穿搭」 / "Green Wool Coat Edit". The colour
    only when the product has one; no English line when a word isn't in the lists above."""
    color = product.colors[0] if len(product.colors) == 1 else ""
    category = CATEGORIES_EN.get(product.category, "")
    core = color.rstrip("色")
    en = next((e for c, e in sorted(COLORS_EN.items(), key=lambda x: -len(x[0])) if core.endswith(c)), "") if core else ""
    lines = [f"{color}{product.category}穿搭"]
    if category and (en or not color):
        lines.append(" ".join(x for x in (en, category, "Edit") if x))
    return lines


PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*([%％]?)\s*的?\s*([一-鿿]{2,5})")  # the recognizer often drops the %
CLAIMED = re.compile(r"([一-鿿]{1,5})\s*(\d+(?:\.\d+)?)\s*%")


def percent_labels(text: str, product: Product) -> list[tuple[str, str, str]]:
    """[("89%", "绵羊毛", small print)] for the percentages in `text` that the product sheet states with the
    same number. Any other number gets no label."""
    out = []
    for m in PERCENT.finditer(text):
        for claim in product.verified_claims:
            hit = next((c for c in CLAIMED.finditer(claim) if c.group(2) == m.group(1)
                        and (m.group(3).startswith(c.group(1)) or c.group(1).endswith(m.group(3)[:2]))), None)
            if hit:
                note = re.search(r"（([^（）]*除外[^（）]*)）", claim)
                out.append((f"{hit.group(2)}%", hit.group(1), note.group(1) if note else ""))
                break
    return out


def with_percent(text: str, product: Product) -> str:
    """「它是89的绵羊毛」 → 「它是89%的绵羊毛」: only where the sheet states that number of that fibre."""
    for m in reversed(list(PERCENT.finditer(text))):
        if not m.group(2) and percent_labels(m.group(0), product):
            text = text[:m.end(1)] + "%" + text[m.end(1):]
    return text


def title_rows(title: str) -> list[str]:
    """Two rows when it has a break of its own, else one."""
    if "\n" in title:
        return [r.strip() for r in title.split("\n") if r.strip()]
    parts = [p for p in re.split(r"[，,。、；;：:]", title.strip()) if p.strip()]
    if len(parts) == 2:
        return [p.strip() for p in parts]
    return ["".join(parts).strip()]  # never broken by count: that splits words


def overlays(tl: Timeline, product: Product, opening_ms: int, title: str = "", accent: str = "", look: str = "",
             face: tuple | None = None) -> list[Overlay]:
    out = []
    rows = title_rows(title) if title else []
    look = look or "slant"
    size = {"slant": 104, "bold": 116, "wide": 92, "stack": 128}.get(look, 104)
    size = min(size, 940 // max((len(r) for r in rows), default=1))
    sizes = [int(size * 0.55), size] if look == "stack" and len(rows) == 2 else [size] * len(rows)
    tall = int(sum(sizes) * 1.25)
    # clear of her face and of the captions: above her head when there is room, else low in front of her
    top = face is not None and face[1] >= (tall + 190) / 1920 and all(c.position == "bottom" for c in tl.captions)
    if face is None:
        top = sum(map(ord, title)) % 2 == 0 and all(c.position == "bottom" for c in tl.captions)
    y = 190 + sizes[0] // 2 if top and rows else 1300 - tall + (sizes[0] // 2 if rows else 0)
    for t, s in zip(rows, sizes, strict=True):
        out.append(Overlay(kind="title", text=t, start_ms=0, end_ms=opening_ms, x=540, y=y, size=s, look=look,
                           accent=accent if accent and accent in t else ""))
        y += int(s * 1.3)
    for c in tl.captions:
        for number, fibre, note in percent_labels(c.text, product)[:1]:
            start, y = c.start_ms, 560
            under = [v for v in tl.video if v.at_ms < c.end_ms and v.at_ms + _len(v) > c.start_ms]
            if any(v.live for v in under):  # never over her face: on the product's picture, or low
                product_at = next((max(v.at_ms, c.start_ms) for v in under if not v.live), None)
                if under[0].live and not under[-1].live and product_at is not None and c.end_ms - product_at >= 600:
                    start = product_at
                else:
                    y = 1080
            for kind, text, at, size in (("number", number, y, 170), ("label", fibre, y + 130, 72), ("note", note, 1840, 30)):
                if text:
                    out.append(Overlay(kind=kind, text=text, start_ms=start, end_ms=c.end_ms, x=540, y=at, size=size))
    return out


# ---- all of it ------------------------------------------------------------------------------------

def finish(tl: Timeline, product: Product, pauses=None, face=None, title: str = "", chars: dict | None = None,
           accent: str = "", look: str = "", details=None) -> Timeline:
    if pauses:
        tl = tighten(tl, cuts_for(tl, pauses, chars))
    tl = tl.model_copy(update={"captions": [c.model_copy(update={"text": with_percent(c.text, product)})
                                            for c in tl.captions]})
    tl = finish_pictures(tl, face)
    if details:
        tl = detail_frames(tl, details, busy=lambda text: bool(percent_labels(text, product)))
    opening = next((v.at_ms for v in tl.video if v.at_ms >= 1000), 1800)
    if tl.video[0].live:  # not the same opening move on every video: push in, pull out, or hold after a settle
        first = tl.video[0]
        z0, z1 = first.zoom
        move = [(1.0, max(z1, 1.1)), (max(z0, 1.0) + 0.14, 1.02), (z0, z1)][sum(map(ord, title + product.name)) % 3]
        tl = tl.model_copy(update={"video": [first.model_copy(update={"zoom": move, "punch": move == (z0, z1)}),
                                             *tl.video[1:]]})
    last = tl.video[-1]
    tl = tl.model_copy(update={"video": [*tl.video[:-1], last.model_copy(update={"out_ms": last.out_ms + TAIL_MS})],
                               "fade_out_ms": min(tl.fade_out_ms, TAIL_MS - 50), "finished": True})
    box = face(tl.video[0].asset_id, tl.video[0].in_ms + 700) if title and face and tl.video[0].live else None
    return tl.model_copy(update={"overlays": overlays(tl, product, min(opening, 2600), title, accent, look, box)})


# ---- the bar ----------------------------------------------------------------------------------------

CUT_OFF_MS = 120  # a picture may change this far from where a phrase starts


def _joined(tl: Timeline, at: int) -> bool:
    """Does another line start here (two different sentences, so nothing is split)?"""
    return any(a.at_ms and a.fade_in and abs(a.at_ms - at) <= 40 for a in tl.audio)


def bar_problems(tl: Timeline, bar) -> list[tuple[str, int | None, str]]:
    """[(check, at_ms, what is wrong)] where a finished timeline falls short of the approved edit."""
    out = []
    lengths = [(_len(v), v.at_ms) for v in tl.video]
    lengths[-1] = (lengths[-1][0] - TAIL_MS, lengths[-1][1])
    avg = sum(n for n, _ in lengths) / len(lengths)
    if avg > bar.max_average_picture_ms:
        out.append(("pace", None, f"平均每个画面 {avg / 1000:.1f} 秒，标准是 {bar.max_average_picture_ms / 1000:.1f} 秒以内"))
    for n, at in lengths:
        if n > bar.max_picture_ms:
            out.append(("long_picture", at, f"{at / 1000:.1f} 秒处的画面停了 {n / 1000:.1f} 秒，"
                                            f"标准是 {bar.max_picture_ms / 1000:.1f} 秒以内"))
    for i, v in enumerate(tl.video):
        for w in tl.video[:i]:
            if v.asset_id == w.asset_id and min(v.out_ms, w.out_ms) - max(v.in_ms, w.in_ms) > 400:
                out.append(("repeated", v.at_ms, f"{v.at_ms / 1000:.1f} 秒处重复了 {w.at_ms / 1000:.1f} 秒处的画面"))
                break
    total = sum(_len(v) for v in tl.video)
    share = sum(_len(v) for v in tl.video if not v.live) / max(1, total)
    if share < bar.min_product_share:
        out.append(("product_share", None, f"商品特写只占 {share:.0%}，标准是 {bar.min_product_share:.0%} 以上"))
    if any(a.kind == "live" for a in tl.audio):
        if 1 - share < bar.min_anchor_share:
            out.append(("anchor_share", None, f"主播出镜只占 {1 - share:.0%}，标准是 {bar.min_anchor_share:.0%} 以上"))
    for a, b in zip(tl.captions, tl.captions[1:]):
        if splits_phrase(a.text, b.text) and not _joined(tl, b.start_ms):
            out.append(("phrase_split", b.start_ms, f"字幕「{a.text} / {b.text}」把一句话断开了"))
    for v in tl.video[1:]:
        if v.montage:  # the try-on opening cuts on its own beat, as the editors' do
            continue
        if tl.captions and min(abs(v.at_ms - c.start_ms) for c in tl.captions) > CUT_OFF_MS:
            out.append(("phrase_cut", v.at_ms, f"{v.at_ms / 1000:.1f} 秒处画面在半句话里切换"))
    for c in tl.captions:
        if len(said(c.text)) > bar.max_caption_chars:
            out.append(("caption_long", c.start_ms, f"字幕「{c.text}」超过 {bar.max_caption_chars} 个字"))
        if c.end_ms - c.start_ms < bar.min_caption_ms:
            out.append(("caption_flash", c.start_ms, f"字幕「{c.text}」只停留 {(c.end_ms - c.start_ms) / 1000:.1f} 秒"))
    return out


def faster(tl: Timeline, s: float) -> Timeline:
    """The finished timeline at `s` times her pace: every time in it, with the replay played faster under it. Sound
    keeps its source times; the renderer speeds the whole voice up, without changing its pitch."""
    if s == 1:
        return tl

    def at(ms: int) -> int:
        return round(ms / s)

    video = []
    for v in tl.video:
        start, end = at(v.at_ms), at(v.at_ms + _len(v))
        video.append(v.model_copy(update={"at_ms": start, "out_ms": v.in_ms + end - start, **(
            {"speed": s, "smooth": "none"} if v.live else {})}))
    return tl.model_copy(update={
        "tempo": s, "video": video, "audio": [a.model_copy(update={"at_ms": at(a.at_ms)}) for a in tl.audio],
        "captions": [c.model_copy(update={"start_ms": at(c.start_ms), "end_ms": at(c.end_ms)}) for c in tl.captions],
        "overlays": [o.model_copy(update={"start_ms": at(o.start_ms), "end_ms": at(o.end_ms)}) for o in tl.overlays],
        "cutouts": [c.model_copy(update={"at_ms": at(c.at_ms), "end_ms": at(c.end_ms), "speed": c.speed * s})
                    for c in tl.cutouts]})
