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
from .contracts import AssetRange, AudioItem, Overlay, Product, Timeline, VideoItem
from .contracts.timeline import FocusWindow

KEEP_PAUSE_MS = 240  # what is left of a pause between two phrases (190 ms at 1.25x)
KEEP_AFTER_MS = 60  # of it, right after the phrase before; the rest is its end, where she breathes in for the next
# (2026-12-08: the middle was cut out, so a breath was cut in two: 「…很亮啊⟨h|h⟩你里面…」; the user asked for natural breaths)
TIGHTEN_FROM_MS = 420  # pauses at least this long are tightened (the editors' videos: hardly any over 400 ms)
ON_LIPS_FROM_MS = 550  # while her lips are in view, only these: a cut there shows
LONG_PAUSE_MS = 900
HELD_PAUSE_MS = 900  # a pause this long inside a phrase is tightened too, to KEEP_HELD_MS (a held breath, not a word)
KEEP_HELD_MS = 300
WORTH_A_CUT_MS = 900
EDGE_MS = 250  # a bit of her picture this short at a cut is absorbed by its neighbour
TAIL_MS = 600  # breathing room after the last word so the ending doesn't cut off abruptly
MIN_CUE_MS = 420
AT_PHRASE_MS = 250  # how far from a pause a caption may start and still be what the pause is for


def _len(v) -> int:
    return v.out_ms - v.in_ms


def _synced(v: VideoItem, a: AudioItem) -> bool:
    """The picture is the moment the words were said. Compared in the replay's time: once the video is played faster
    (`faster`), a picture that starts before her words (breathe) is off by a share of that lead in the video's time
    (40 ms at 1.25x), and her held picture failed the bar as too long (亦安时予, 2026-12-03)."""
    s = v.speed or 1.0
    return (a.kind == "live" and v.asset_id == a.asset_id
            and abs((v.in_ms - v.at_ms * s) - (a.in_ms - a.at_ms * s)) <= 20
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
            phrase = ((chars is None or (line is not None and between_phrases((s, e), line)))
                      and any(x - AT_PHRASE_MS <= c.start_ms <= y + AT_PHRASE_MS for c in tl.captions))
            # inside a phrase only a held breath: 「脖子露一指⟨0.8 s⟩超美丽」 (一帘竹吟, 2026-12-04); no word lasts that long
            held = not phrase and e - s >= HELD_PAUSE_MS
            if not phrase and not held:
                continue
            on_lips = any(v.at_ms + EDGE_MS < x and y < v.at_ms + _len(v) - EDGE_MS
                          and any(_synced(v, a) for a in tl.audio) for v in tl.video)
            if held and on_lips:  # a jump in her picture inside a phrase (一帘竹吟 failed the bar so, 2026-12-04)
                continue
            if on_lips and e - s < LONG_PAUSE_MS and any(
                    v.at_ms <= x and y <= v.at_ms + _len(v) and min(x - v.at_ms, v.at_ms + _len(v) - y) < WORTH_A_CUT_MS
                    for v in tl.video):  # it would leave a flash of her on one side
                continue
            keep = KEEP_HELD_MS if held else KEEP_PAUSE_MS
            if e - s >= (ON_LIPS_FROM_MS if on_lips else TIGHTEN_FROM_MS):
                cuts.append((x + KEEP_AFTER_MS, y - (keep - KEEP_AFTER_MS)))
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


JOIN_PAUSE_MS = 350  # added where one line meets a line from elsewhere in the replay, at most (280 ms at 1.25x)
# Measured 2026-12-03 (人间晚秋): from the end of one line to the start of the next only 60-80 ms was quiet, a pause
# inside a phrase, so a new sentence followed straight on and the join sounded rushed; the editors' pauses at a
# sentence end are 200-400 ms. The replay seldom has that much clean quiet to borrow (she runs on, or says 「对」), so
# the pause is added: the renderer fills it with the room's own sound (workers/finish_render.room_fill).


def line_joins(tl: Timeline) -> list[int]:
    """Where a live line starts that doesn't continue the sound before it (another place in the replay)."""
    out, prev = [], None
    for a in sorted(tl.audio, key=lambda a: a.at_ms):
        if a.kind != "live":
            prev = None
            continue
        if prev is not None and a.fade_in and not (a.asset_id == prev.asset_id and abs(prev.out_ms - a.in_ms) <= 2):
            out.append(a.at_ms)
        prev = a
    return out


HOLD_MS = 10_000  # a held picture of her changes size at the next phrase after this long (a 20 s line: two)


def steady(tl: Timeline, hold_ms: int = HOLD_MS) -> Timeline:
    """Her picture held while she makes one point: neighbouring pictures of her that run straight on in the replay
    (same moment, nothing between them, no new line) are one picture, with one slow move. They were cut at every
    phrase, each with its own size, and the video jumped every 1-2 s while she talked on (2026-12-03 review; the
    editors hold her for 4-7 s, 野序逐光 for 19 s, and cut away only to the product or to another point)."""
    joins = set(line_joins(tl))
    out: list[VideoItem] = []
    for v in tl.video:
        p = out[-1] if out else None
        if (p is not None and p.asset_id == v.asset_id and not p.montage and not v.montage and not p.frame
                and not v.frame and abs(p.at_ms + _len(p) - v.at_ms) <= 20 and abs(p.out_ms - v.in_ms) <= 40
                and v.at_ms not in joins and _len(p) < hold_ms and any(_synced(p, a) for a in tl.audio)
                and any(_synced(v, a) for a in tl.audio)):
            out[-1] = p.model_copy(update={"out_ms": p.out_ms + (v.at_ms + _len(v) - (p.at_ms + _len(p)))})
        else:
            out.append(v)
    return tl.model_copy(update={"video": out})


JOIN_TARGET_MS = 400  # the whole pause at a join, the silence the cuts left included (320 ms at 1.25x)
JOIN_LEAST_MS = 150  # added at every join all the same: two lines 116 ms apart ran together, and the listening check
# lost the end of the first (「…羽绒服啊」 + 「基础又好穿」, 红蔷迷梦 2026-12-04)
# Measured 2026-12-04: the cuts already leave 150-360 ms of quiet at a join, and 200 ms more made 416-448 ms pauses
# (一帘竹吟) where the editors' longest are 250-290 ms; so only what is missing is added.
# 2026-12-08 (人间晚秋, the user: "make the breaths and pauses sound natural"): measured in the finished video the
# pauses at its 7 joins were 256, 192, 0, 128, 192, 64, 256 ms — two sentences ran straight on — and each was a
# 60 ms piece of the room looped, not her. Now a join's pause is at least JOIN_LEAST_MS longer, up to JOIN_TARGET_MS,
# and is her own sound from just before the next line (join_lead: her breath, the room) wherever the replay is
# quiet there; the looped room only makes up what that can't.
LEAD_AFTER_MS = 80  # a borrowed lead starts this long after the word before it in the replay has stopped
LEAD_MOST_MS = 400


def join_quiet(tl: Timeline, pauses) -> dict[int, int]:
    """{join: ms of quiet already there}: after the last word of the line before and before the first of the next.
    `pauses(asset, in, out)` → [(start, end)] in the source, as cuts_for; it reads a little past both edges."""
    out = {}
    live = sorted((a for a in tl.audio if a.kind == "live"), key=lambda a: a.at_ms)
    for j in line_joins(tl):
        nxt = next((a for a in live if a.at_ms == j), None)
        prev = next((a for a in reversed(live) if a.at_ms < j), None)
        if nxt is None or prev is None:
            continue
        def around(a):
            try:
                return pauses(a.asset_id, a.in_ms, a.out_ms, edges=True)
            except TypeError:  # one that reads past the edges by itself
                return pauses(a.asset_id, a.in_ms, a.out_ms)

        try:
            tail = max((prev.out_ms - max(s, prev.in_ms) for s, e in around(prev) if s < prev.out_ms <= e + 40), default=0)
            head = max((min(e, nxt.out_ms) - nxt.in_ms for s, e in around(nxt) if s - 40 <= nxt.in_ms < e), default=0)
        except Exception:  # noqa: BLE001  not measured: the whole pause is added
            continue
        out[j] = max(0, tail) + max(0, head)
    return out


def join_lead(tl: Timeline, pauses) -> dict[int, int]:
    """{join: ms of the replay just before the next line's first sound where nobody speaks}: what of its own sound
    (her breath, the room) can be played in the pause before it. `pauses` as for join_quiet."""
    out = {}
    live = [a for a in tl.audio if a.kind == "live"]
    for j in line_joins(tl):
        nxt = next((a for a in live if a.at_ms == j), None)
        if nxt is None:
            continue
        try:
            try:
                found = pauses(nxt.asset_id, nxt.in_ms, nxt.out_ms, edges=True)
            except TypeError:
                found = pauses(nxt.asset_id, nxt.in_ms, nxt.out_ms)
        except Exception:  # noqa: BLE001  not measured: none borrowed
            continue
        room = max((nxt.in_ms - s - LEAD_AFTER_MS for s, e in found if s < nxt.in_ms <= e + 40), default=0)
        if room > 0:
            out[j] = min(room, LEAD_MOST_MS, nxt.in_ms)
    return out


def breathe(tl: Timeline, pause_ms: int = JOIN_PAUSE_MS, quiet: dict[int, int] | None = None,
            lead: dict[int, int] | None = None) -> Timeline:
    """A sentence's pause at every line join: what comes after moves on by `pause_ms`, or by what is missing of
    JOIN_TARGET_MS when `quiet` ({join: ms of quiet already there}, join_quiet) says. The picture that starts at the
    join starts that much sooner, and her own picture for the new line from that much earlier in the replay (her lips
    stay on her words); a picture running across the join plays on longer; captions wait for their words."""
    quiet = quiet or {}
    add = {j: pause_ms if j not in quiet else max(min(pause_ms, JOIN_LEAST_MS), min(pause_ms, JOIN_TARGET_MS - quiet[j]))
           for j in line_joins(tl)}
    joins = [j for j, n in add.items() if n > 0]
    if not joins or pause_ms <= 0:
        return tl

    def shift(t: int) -> int:
        return t + sum(add[j] for j in joins if t >= j)

    lead = lead or {}

    def voiced(a: AudioItem) -> AudioItem:  # the line after a join starts sooner, on her own sound before it
        use = min(add[a.at_ms], lead.get(a.at_ms, 0)) if a.at_ms in joins and a.kind == "live" else 0
        return a.model_copy(update={"at_ms": shift(a.at_ms) - use, "in_ms": a.in_ms - use})

    video = []
    for v in tl.video:
        s, e = v.at_ms, v.at_ms + _len(v)
        start, end = shift(s) - (add[s] if s in joins else 0), shift(e - 1) + 1
        back = add[s] if s in joins and any(_synced(v, a) for a in tl.audio) else 0
        src = max(0, v.in_ms - back)
        video.append(v.model_copy(update={"at_ms": start, "in_ms": src, "out_ms": src + end - start}))
    return tl.model_copy(update={
        "video": video, "audio": [voiced(a) for a in tl.audio],
        "captions": [c.model_copy(update={"start_ms": shift(c.start_ms), "end_ms": shift(c.end_ms - 1) + 1})
                     for c in tl.captions]})  # one ending at the join goes with its words, not over the pause


VOICE_PAUSE_MS = 180  # natural breath between distinct TTS voice lines in material mode


def breathe_voice(tl: Timeline, pause_ms: int = VOICE_PAUSE_MS) -> Timeline:
    """Add a brief natural pause between distinct TTS clips in material mode, keeping cuts on phrase edges."""
    if pause_ms <= 0:
        return tl
    joins, prev = [], None
    for a in sorted(tl.audio, key=lambda a: a.at_ms):
        if a.kind != "voice":
            prev = None
            continue
        if prev is not None and a.asset_id != prev.asset_id and a.at_ms > prev.at_ms:
            joins.append(a.at_ms)
        prev = a
    if not joins:
        return tl

    def shift(t: int) -> int:
        return t + sum(pause_ms for j in joins if t >= j)

    video = []
    for v in tl.video:
        s, e = v.at_ms, v.at_ms + _len(v)
        # Video ends at a join: hold the outgoing picture through the breath so the next cut lands on the new line.
        start = shift(s)
        end = shift(e) if e in joins else shift(e - 1) + 1
        video.append(v.model_copy(update={"at_ms": start, "out_ms": v.in_ms + end - start}))
    return tl.model_copy(update={
        "video": video,
        "audio": [a.model_copy(update={"at_ms": shift(a.at_ms)}) for a in tl.audio],
        "captions": [c.model_copy(update={"start_ms": shift(c.start_ms), "end_ms": shift(c.end_ms - 1) + 1})
                     for c in tl.captions],
    })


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
    """The first and the last picture get a slow push or pull (every other one holds still: straight cuts, as the
    editors cut), and, for the replay, how it is made smooth. `face(asset, ms)`
    → (x, y, w, h) as shares of the frame, or None: she is framed on it, and never loses the top of her
    head. Where two pictures of her meet, their sizes differ clearly: a cut, not a jump."""
    out: list[VideoItem] = []
    prev_z: float | None = None  # how close the picture before was, when it was her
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
            if n == 0 and not live_assets:
                z0, z1 = (1.0, 1.09)
            else:
                z0, z1 = (1.0, 1.045) if n % 2 == 0 else (1.045, 1.0)
            focus, prev_z = (0.5, 0.5), None
        if 0 < n < len(tl.video) - 1 and (live_assets or v.frame or v.focus_windows):
            z1 = z0
        punch = False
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
MIN_FRAME_MS = 1200  # on screen: 0.7 s was a flash (奶芙蜜桃, 2026-12-09: 0.69 s)
LEAD_LEAST_MS = 1000  # of the plain picture before a frame: less, and the frame starts with the picture (一帘竹吟: 0.67 s)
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
                start = v.at_ms if c.start_ms - v.at_ms < LEAD_LEAST_MS else c.start_ms
                stop = next((d.start_ms for d in tl.captions if d.start_ms >= c.end_ms - 60), end)
                stop = end if end - stop < LEAD_LEAST_MS or stop - start < MIN_FRAME_MS else stop
                asks.append((i, start, stop, word, c.text))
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
                                          "frame_style": "spotlight", "punch": False}))
        if v.at_ms + _len(v) > b:
            parts.append(v.model_copy(update={"at_ms": b, "in_ms": v.in_ms + b - v.at_ms, "punch": False}))
        video[i:i + 1] = parts
        if frame[1] + frame[3] / 2 > CAPTION_TOP:  # a low frame: her words go above it while it is there
            captions = [c.model_copy(update={"position": "top"}) if a <= c.start_ms < b else c for c in captions]
    return tl.model_copy(update={"video": video, "captions": captions})


def _held(one, two) -> tuple[float, float, float, float] | None:
    """Both boxes around the same place (it stayed in view): the two together; else None."""
    if not all(box and len(box) == 4 and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1
               for box in (one, two)):
        return None
    # A fixed frame would visibly lag a detail that moves, even if the two boxes still overlap.
    for low, high in ((0, 2), (1, 3)):
        span = max(one[high] - one[low], two[high] - two[low])
        if abs(one[low] + one[high] - two[low] - two[high]) > 0.65 * span:
            return None
    w = min(one[2], two[2]) - max(one[0], two[0])
    h = min(one[3], two[3]) - max(one[1], two[1])
    both = max(0.0, w) * max(0.0, h)
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    if both / (area(one) + area(two) - both) < HELD:
        return None
    return min(one[0], two[0]), min(one[1], two[1]), max(one[2], two[2]), max(one[3], two[3])


def editorial_focus(tl: Timeline, find) -> Timeline:
    """Locate the parts spoken over the finished pictures; effects do not split either track."""
    candidates = []
    structural = ("下摆", "袖口", "拉链", "门襟", "口袋", "纽扣", "扣子")
    for index, shot in enumerate(tl.video[1:], 1):
        if shot.frame or shot.focus_windows:
            continue
        shot_end = shot.at_ms + _len(shot)
        for cue in tl.captions:
            if not shot.at_ms <= cue.start_ms < shot_end:
                continue
            part = next((word for word in DETAILS if word in cue.text), None)
            stop = min(cue.end_ms, shot_end, cue.start_ms + 1900)
            if not part or stop - cue.start_ms < 950:
                continue
            priority = (2 if part in structural else 0) + (2 if "防风" in cue.text or "收口" in cue.text else 0)
            candidates.append((priority, index, cue, stop, part))
    candidates.sort(key=lambda candidate: (-candidate[0], candidate[2].start_ms))
    # Look at two points within each candidate, including multiple phrases in a single picture.
    chosen, seen = [], set()
    for candidate in candidates:
        _, index, _, _, part = candidate
        key = (index, part)
        if key not in seen:
            chosen.append(candidate)
            seen.add(key)
        if len(chosen) == FRAME_ASKS:
            break
    probes = [
        (shot.asset_id, shot.in_ms + round((cue.start_ms - shot.at_ms + (stop - cue.start_ms) * fraction)
                                           * shot.speed), part, cue.text)
        for _, index, cue, stop, part in chosen for shot in [tl.video[index]] for fraction in (0.27, 0.72)
    ]
    if not probes:
        return tl
    boxes = find(probes)
    video = list(tl.video)
    top_cues = set()
    used_parts = set()
    for n, (_, index, cue, stop, part) in enumerate(chosen):
        shot = video[index]
        if part in used_parts or not (held := _held(boxes[2 * n], boxes[2 * n + 1])):
            continue
        # Keep the target inside the frame across the zoom range of this whole emphasis interval.
        projected = [_project_focus(held, shot, at) for at in (cue.start_ms, stop)]
        x0, y0 = (min(box[k] for box in projected) for k in (0, 1))
        x1, y1 = (max(box[k] for box in projected) for k in (2, 3))
        area = (x1 - x0) * (y1 - y0)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(1, x1), min(1, y1)
        width, height = x1 - x0, y1 - y0
        if not (0.08 <= width <= 0.78 and 0.06 <= height <= 0.56 and width * height >= area * 0.82):
            continue
        box = ((x0 + x1) / 2, (y0 + y1) / 2, width + 0.025, height + 0.025)
        window = FocusWindow(start_ms=cue.start_ms - shot.at_ms, end_ms=stop - shot.at_ms, box=box)
        if any(w.start_ms < window.end_ms and window.start_ms < w.end_ms for w in shot.focus_windows):
            continue
        video[index] = shot.model_copy(update={"focus_windows": [*shot.focus_windows, window]})
        used_parts.add(part)
        if y1 > CAPTION_TOP:
            top_cues.add(cue.start_ms)
        if len(used_parts) >= FRAMES:
            break
    if top_cues:
        ordered_top = sorted(top_cues)
        bridged_ranges = []
        for a, b in zip(ordered_top, ordered_top[1:], strict=False):
            if b - a <= 3500:
                bridged_ranges.append((a, b))
        captions = [
            c.model_copy(update={"position": "top"})
            if c.start_ms in top_cues or any(a <= c.start_ms <= b for a, b in bridged_ranges)
            else c
            for c in tl.captions
        ]
    else:
        captions = list(tl.captions)
    return tl.model_copy(update={"video": video, "captions": captions})


def _project_focus(box, shot: VideoItem, at: int) -> tuple:
    from .workers.finish_render import ease

    f = ease((at - shot.at_ms) / _len(shot))
    zoom = shot.zoom[0] + (shot.zoom[1] - shot.zoom[0]) * f
    origin = [min(max(c - 0.5 / zoom, 0), 1 - 1 / zoom) for c in shot.focus]
    return tuple((v - origin[k % 2]) * zoom for k, v in enumerate(box))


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


CAPTION_MARKS = re.compile(r"[，,。、；;：:！!？?~～…]+")


def on_screen(text: str) -> str:
    """A caption as the editors set it: no punctuation (a comma inside becomes a space, the ends are trimmed).
    「这打底好美好美,好好看呐」 went out with its comma (一帘竹吟, 2026-12-07)."""
    return re.sub(r"\s+", " ", CAPTION_MARKS.sub(" ", text)).strip()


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
           accent: str = "", look: str = "", details=None, hosts: dict | None = None, mascot: bool = False) -> Timeline:
    if pauses:
        tl = tighten(tl, cuts_for(tl, pauses, chars))
    tl = steady(breathe(tl, quiet=join_quiet(tl, pauses) if pauses else None,
                        lead=join_lead(tl, pauses) if pauses else None))
    tl = tl.model_copy(update={"captions": [c.model_copy(update={"text": on_screen(with_percent(c.text, product))})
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
                               "fade_out_ms": max(min(tl.fade_out_ms, TAIL_MS - 100), 400), "finished": True})
    box = face(tl.video[0].asset_id, tl.video[0].in_ms + 700) if title and face and tl.video[0].live else None
    out = overlays(tl, product, min(opening, 2600), title, accent, look, box)
    end = tl.duration_ms
    tag = host_tag(product, hosts or {}) if any(a.kind == "live" for a in tl.audio) else ""  # only where she is seen
    if tag:  # after the title, which may stand at the top
        start = max((o.end_ms for o in out if o.kind == "title"), default=0)
        out.append(Overlay(kind="host", text=tag, start_ms=start, end_ms=end, x=1030, y=150, size=56))
    if mascot:
        out.append(Overlay(kind="progress", text="", start_ms=0, end_ms=end, x=70, y=1868, size=44))
    return tl.model_copy(update={"overlays": out})


CALLOUT_HINTS = (
    ("毛领的一个拼接", "毛领拼接"),
    ("拼接的狐狸毛领", "毛领拼接"),
    ("拼接的毛领", "毛领拼接"),
    ("毛领拼接", "毛领拼接"),
    ("比较低的领子", "低领设计"),
    ("蓬松度", "蓬松轮廓"),
    ("双拉头拉链", "双头拉链"),
    ("双拉头的拉链", "双头拉链"),
    ("双头拉链", "双头拉链"),
    ("磁吸扣", "磁吸扣"),
    ("一贴一吸", "磁吸扣"),
    ("松紧的一个防风下摆", "下摆收口"),
    ("防风下摆", "下摆收口"),
    ("撞色圆领", "撞色圆领"),
    ("撞色领", "撞色圆领"),
    ("圆领偏偏换了个颜色", "撞色圆领"),
    ("细条纹", "细条纹设计"),
    ("版型宽松", "宽松版型"),
    ("宽松得刚刚好", "宽松版型"),
    ("中长款", "中长款版型"),
    ("层次感", "叠穿有层次"),
    ("露出内搭就有层次", "叠穿有层次"),
    ("韩系感", "韩系氛围感"),
    ("黄黑皮", "黄黑皮显白"),
    ("巨显白", "黄黑皮显白"),
    ("很显白", "上身显白"),
    ("不显壮", "显瘦不显壮"),
    ("不臃肿", "显瘦不臃肿"),
    ("显瘦", "上身显瘦"),
    ("颜色高级", "高级配色"),
    ("穿上身之后", "上身看版型"),
    ("一上身", "上身看版型"),
    ("上身效果", "上身看版型"),
    ("穿起来", "上身看版型"),
    ("凹造型", "上身看版型"),
    ("有氛围感", "上身看版型"),
    ("氛围感", "上身看版型"),
)
CALLOUT_PARTS = {
    "毛领拼接": {"毛领", "领口", "领子"},
    "低领设计": {"领口", "领子"},
    "撞色圆领": {"领口", "领子", "圆领"},
    "双头拉链": {"拉链"},
    "磁吸扣": {"磁吸扣", "扣子", "纽扣", "按扣"},
    "下摆收口": {"下摆"},
}
WORN_CALLOUTS = {"上身看版型", "蓬松轮廓"}
PRODUCT_CALLOUTS = {
    "细条纹设计", "宽松版型", "中长款版型", "叠穿有层次", "韩系氛围感",
    "黄黑皮显白", "上身显白", "显瘦不显壮", "显瘦不臃肿", "上身显瘦", "高级配色",
}


def showcase_packaging(tl: Timeline, product: Product, hosts: dict, *, title: str,
                       footage: list[tuple[str, AssetRange]],
                       presenter_assets: set[str] | None = None) -> Timeline:
    """Add optional graphics and product-shot movement to a finished timeline."""
    opening_ms = min(tl.video[1].at_ms if len(tl.video) > 1 else tl.duration_ms, 2400)
    out = [item for item in tl.overlays if item.kind not in ("title", "host")]
    out.extend(item for item in overlays(tl, product, opening_ms, title=title, look="stack")
               if item.kind == "title")
    tag = host_tag(product, hosts) if any(a.kind == "live" for a in tl.audio) else ""
    if tag:
        start = max((item.end_ms for item in out if item.kind == "title"), default=0)
        out.append(Overlay(kind="host", text=tag, start_ms=start, end_ms=tl.duration_ms,
                           x=68, y=178, size=64, look="editorial"))
    callouts = _callout_labels(tl, opening_ms, footage, presenter_assets=presenter_assets)
    out.extend(callout for _, callout in callouts)
    video = list(tl.video)
    for index, label in callouts:
        shot = video[index]
        if label.text != "上身看版型" and shot.zoom[0] == shot.zoom[1]:
            start = shot.zoom[0]
            end = min(start + 0.06, 1.15) if start < 1.15 else start
            video[index] = shot.model_copy(update={"zoom": (start, round(end, 3))})
    return tl.model_copy(update={"overlays": out, "video": video})


def _callout_labels(tl: Timeline, after_ms: int, footage: list[tuple[str, AssetRange]],
                    presenter_assets: set[str] | None = None) -> list[tuple[int, Overlay]]:
    """Place caption-derived labels inside the relevant product insert, clear of other graphics."""
    labels: list[tuple[int, Overlay]] = []
    last_at = after_ms - 5000
    seen: set[str] = set()
    replays = {audio.asset_id for audio in tl.audio if audio.kind == "live"}
    for index, shot in enumerate(tl.video[1:-1], start=1):
        if shot.live or shot.asset_id in replays or shot.frame or _len(shot) < 1400:
            continue
        shot_end = min(tl.video[index + 1].at_ms, shot.at_ms + _len(shot))
        cues = [c for c in tl.captions if shot.at_ms <= c.start_ms < shot_end]
        candidates = [(c.start_ms, tag) for c in cues for kw, tag in CALLOUT_HINTS
                      if kw in c.text and tag not in seen]
        match = next(((at, tag) for at, tag in candidates
                      if _shot_supports_callout(shot, at - shot.at_ms, tag, footage, presenter_assets)), None)
        if not match and presenter_assets and shot.asset_id in presenter_assets and "上身看版型" not in seen and cues:
            match = (cues[0].start_ms, "上身看版型")
        if not match:
            continue
        spoken_at, hit = match
        start = max(spoken_at + 120, after_ms, 2800)
        stop = min(start + 2300, shot_end - 80)
        if start - last_at < 4500 or stop - start < 1100 or any(
            item.kind in ("label", "number", "sticker") and item.start_ms < stop and start < item.end_ms
            for item in tl.overlays
        ) or any(
            shot.at_ms + window.start_ms < stop and start < shot.at_ms + window.end_ms
            for window in shot.focus_windows
        ):
            continue
        # A top caption occupies the area immediately above this label.
        y = 475 if any(c.position == "top" for c in cues) else 390
        labels.append((index, Overlay(kind="sticker", text=hit, start_ms=start, end_ms=stop,
                                      x=74, y=y, size=48, look="editorial")))
        seen.add(hit)
        last_at = start
        if len(labels) >= 3:
            break
    return labels


def _shot_supports_callout(shot: VideoItem, offset: int, label: str, footage: list[tuple[str, AssetRange]],
                           presenter_assets: set[str] | None = None) -> bool:
    """Use the library's evidence for this asset and time, including when a clip is played faster."""
    if label in WORN_CALLOUTS and presenter_assets and shot.asset_id in presenter_assets:
        return True
    start = shot.in_ms + round((offset + 120) * shot.speed)
    end = shot.in_ms + round(min(_len(shot) - 80, offset + 2420) * shot.speed)
    need = min(700, max(1, (end - start) // 2))
    for asset, filed in footage:
        if asset != shot.asset_id or filed.quality == "bad":
            continue
        overlap = min(end, filed.end_ms) - max(start, filed.start_ms)
        if overlap < need:
            continue
        if label in WORN_CALLOUTS:
            if filed.shot_type in ("look_full", "look_half"):
                return True
        elif label in PRODUCT_CALLOUTS:
            if filed.shot_type in ("look_full", "look_half", "hanging", "flat_lay", "detail_fabric", "detail_fit"):
                return True
        elif CALLOUT_PARTS.get(label, set()).intersection(filed.parts):
            return True
    return False


def retail_graphics(tl: Timeline, product_name: str) -> Timeline:
    """Style short feature labels as stickers and add a quiet product watermark."""
    overlays = [o.model_copy(update={"kind": "sticker"}) if o.kind == "label" and o.size <= 48 else o
                for o in tl.overlays if o.kind != "watermark"]
    if not any(o.kind == "host" and o.look == "editorial" for o in overlays):
        overlays.append(Overlay(kind="watermark", text=product_name, start_ms=0, end_ms=tl.duration_ms,
                                x=54, y=94, size=34))
    return tl.model_copy(update={"overlays": overlays})


BOTTOMS = ("裤", "裙")


def host_tag(product: Product, hosts: dict) -> str:
    """「大骨架科科」 over 「168/110」: her figure as she calls it for this kind of piece, her name, height (cm) / weight
    (斤), the shop's editors' tag in the top corner, so a viewer can judge the fit on her. Empty when she isn't listed."""
    h = hosts.get(product.anchor or "") or {}
    if not h.get("height") or not h.get("weight"):
        return ""
    bottom = any(w in f"{product.category}{product.name}" for w in BOTTOMS)
    figure = str(h.get("bottom" if bottom else "top") or "")
    return f"{figure}{product.anchor}\n{h['height']}/{h['weight']}"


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
    # her picture while she talks on is held, as the editors do (steady); the pace is that of everything else
    talking = {k for k, v in enumerate(tl.video) if v.live and any(_synced(v, a) for a in tl.audio)}
    paced = [x for k, x in enumerate(lengths) if k not in talking]
    avg = sum(n for n, _ in paced) / len(paced) if paced else 0
    if avg > bar.max_average_picture_ms:
        out.append(("pace", None, f"平均每个画面 {avg / 1000:.1f} 秒，标准是 {bar.max_average_picture_ms / 1000:.1f} 秒以内"))
    for k, (n, at) in enumerate(lengths):
        if n > (bar.max_talking_ms if k in talking else bar.max_picture_ms):
            out.append(("long_picture", at, f"{at / 1000:.1f} 秒处的画面停了 {n / 1000:.1f} 秒，"
                                            f"标准是 {(bar.max_talking_ms if k in talking else bar.max_picture_ms) / 1000:.1f} 秒以内"))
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
        showing = any(c.start_ms < v.at_ms < c.end_ms for c in tl.captions)  # none: in a pause (breathe), no phrase cut
        if tl.captions and showing and min(abs(v.at_ms - c.start_ms) for c in tl.captions) > CUT_OFF_MS:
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
