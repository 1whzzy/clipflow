"""Does each line of the narration sound like its words, from the first to the last?

Word times are off by up to a few hundred ms, and where the anchor runs straight on there is no pause to cut
in: 「说了，我们的羽绒服…」, 「好你你很多买回去…」 (2026-11-30). So every quote is listened to as it was cut
(pilot/scripts/edge_check.py), several ways, and what is heard is compared with what its line says. Words that
belong to a neighbour are cut off, clipped words are brought back, and the new cut is listened to again before
it is used. Only the edges move; what is said in between is compared and reported.

Pure functions here: comparing texts and choosing cuts. The listening is in pilot/scripts/edge_check.py.
"""
import re
from difflib import SequenceMatcher

PUNCT = re.compile(r"[\s，。！？、,.!?；;：:“”\"'…~～%％]")
FILLERS = set("呢啊吧呀嘛哈哦嗯呃哎诶啦的了哇")  # 哇: 「哇我这个德绒太舒服了」 failed 温润素言 (2026-12-03)
SOFT_STARTS = ("然后", "所以", "而且", "但是", "因为", "就是", "那个", "那", "对")  # a line that loses one of these at its
# start still says all it means (「然后你外边搭大衣也行」 → 「你外边搭大衣也行」, 奶芙蜜桃 2026-12-03): not a fault  # one of these more or less at an edge is how she talks, or a mishearing
VOTES = 2  # this many hearings must agree on stray words before a cut is moved
SAME = str.maketrans("他她祂妳您裏裡麼這個來說對過還沒會們時後為買", "它它它你你里里么这个来说对过还没会们时后为买")
INVENTED = ("请不吝点赞", "明镜与点点", "点点栏目", "字幕", "独播剧场", "television", "请使用简体中文", "以下是")
QUIET_BELOW_DB = 13.0  # this much below her voice in the line is silence between words (music stays under it)
SILENT_MS = 40  # shorter dips are inside syllables
RUNS_ON_MS = 220  # words closer than this are said in one go
SURE = 0.85  # of a line's characters must be heard for its times to be used
MIN_MATCH = 0.6  # below this the recognizer didn't hear the line (music, an invented credit): no verdict
INSIDE = 3  # this many characters heard but not in the line (or the reverse): the caption isn't what she says


def plain(text: str) -> str:
    return PUNCT.sub("", re.sub(r"(?<=\d)\.(?=\d)", "点", text or "")).translate(SAME).lower()


def _small(text: str) -> bool:
    """Nothing worth moving a cut for: empty, or a filler or two."""
    return not text or (len(text) <= 2 and set(text) <= FILLERS) or (len(text) == 1 and text.isascii())


class Compared:
    """How one hearing differs from the line: at its start, at its end, inside."""

    def __init__(self, line: str, heard: str):
        self.line, self.heard = plain(line), plain(heard)
        m = SequenceMatcher(None, self.line, self.heard, autojunk=False)
        self.match = m.ratio()
        self.known = bool(self.heard) and self.match >= MIN_MATCH and not any(w in heard.lower() for w in INVENTED)
        before = after = lost_start = lost_end = ""  # heard but not in the line; in the line but not heard
        self.inside: list[tuple[str, str]] = []  # (in the line, heard)
        ops = m.get_opcodes()
        for n, (tag, a, b, c, d) in enumerate(ops):
            if tag == "equal":
                continue
            said, got = self.line[a:b], self.heard[c:d]
            extra, missing = max(0, len(got) - len(said)), max(0, len(said) - len(got))  # equal length: a mishearing
            if n == 0:
                before, lost_start = got[:extra], said[:missing]
            elif n == len(ops) - 1:
                after, lost_end = got[len(got) - extra:], said[len(said) - missing:]
            elif extra >= INSIDE or missing >= INSIDE:
                self.inside.append((said, got))
        self.stray_start, self.stray_end, self.clipped_start, self.clipped_end = (
            "" if _small(x) else x for x in (before, after, lost_start, lost_end))


def stray_around(line: str, words: list, start: int, end: int) -> tuple[str, str, float | None, float | None]:
    """(words before the line but inside the cut, words after it but inside, when the line starts, when it
    ends), from the words (text, start ms, end ms) of a hearing with the audio around the cut."""
    said, chars = plain(line), []
    for w, a, b in words:
        w = plain(w)
        chars += [(ch, a + (b - a) * k / len(w), a + (b - a) * (k + 1) / len(w)) for k, ch in enumerate(w)]
    heard = "".join(c for c, _, _ in chars)
    blocks = [b for b in SequenceMatcher(None, said, heard, autojunk=False).get_matching_blocks() if b.size >= 2]
    if not blocks or sum(b.size for b in blocks) < MIN_MATCH * len(said):
        return "", "", None, None
    first, last = blocks[0], blocks[-1]
    short = len(said) - (last.a + last.size)
    if first.a > 2 or short > 2:  # its edges weren't recognized: no verdict
        return "", "", None, None
    p, q = max(0, first.b - first.a), min(len(chars), last.b + last.size + short)
    before = "".join(c for c, a, b in chars[:p] if (a + b) / 2 >= start + 60)
    after = "".join(c for c, a, b in chars[q:] if (a + b) / 2 <= end - 60)
    return ("" if _small(before) else before, "" if _small(after) else after, chars[p][1], chars[q - 1][2])


class Verdict:
    """What several hearings of one cut say together: the whole line twice, its first and last seconds alone,
    and with the audio around it. One hearing varies and invents."""

    def __init__(self, line: str, whole: list[str], head: str, tail: str, around: list, start: int, end: int):
        n, h, t = plain(line), plain(head), plain(tail)
        full = [Compared(line, x) for x in whole]
        known = [c for c in full if c.known]
        self.known = bool(known)
        self.best = max(known or full, key=lambda c: c.match)
        self.heard = self.best.heard
        ch, ct = Compared(n[:len(h)], h), Compared(n[max(0, len(n) - len(t)):], t)
        before, after, self.t_start, self.t_end = stray_around(line, around, start, end)
        self.stray_start = _agree([c.stray_start for c in known] + [ch.stray_start if ch.known else "", before])
        self.stray_end = _agree([c.stray_end for c in known] + [ct.stray_end if ct.known else "", after])
        # clipped only when no hearing has it, the edge alone included
        self.clipped_start = min((c.clipped_start for c in known), key=len, default="")
        if self.clipped_start and _has(h[:len(self.clipped_start) + 4], self.clipped_start):
            self.clipped_start = ""
        if self.clipped_start in SOFT_STARTS:
            self.clipped_start = ""
        self.clipped_end = min((c.clipped_end for c in known), key=len, default="")
        if self.clipped_end and _has(t[max(0, len(t) - len(self.clipped_end) - 4):], self.clipped_end):
            self.clipped_end = ""
        near = Compared(line, "".join(w for w, a, b in around if a >= start - 80 and b <= end + 80))
        self.inside = _both([c.inside for c in known] + ([near.inside] if near.known else []))
        # words "not said" that a hearing has word for word, where they belong in the line, were said: the other
        # hearings dropped them (一帘竹吟, 2026-12-07: 「这多好看了」 after a 0.6 s drawl, heard by one hearing of three;
        # the hearings are prompted with nothing of the line, so one can't have copied it)
        said_by = [plain(x) for x in whole] + [plain("".join(w for w, _, _ in around))]
        self.inside = [(a, b) for a, b in self.inside if b or not _heard_in_place(n, plain(a), said_by)]
        self.torn = torn_word(n, around, start, end) if known else ""

    @property
    def start_ok(self) -> bool:
        return not (self.stray_start or self.clipped_start)

    @property
    def end_ok(self) -> bool:
        return not (self.stray_end or self.clipped_end)

    @property
    def ok(self) -> bool:
        return self.known and self.start_ok and self.end_ok and not self.inside and not self.torn

    def note(self) -> str:
        out = [f"{where}「{text}」" for where, text in (
            ("开头多出", self.stray_start), ("开头少了", self.clipped_start),
            ("结尾多出", self.stray_end), ("结尾少了", self.clipped_end)) if text]
        out += [f"字幕「{a}」实际说的是「{b}」" if a and b else f"有一句「{b}」字幕里没有" if b else f"字幕里的「{a}」没有说"
                for a, b in self.inside]
        out += [f"断在词中间「{self.torn}」"] if self.torn else []
        return "；".join(out)


def _heard_in_place(line: str, words: str, hearings: list[str]) -> bool:
    """Does a hearing have these words of the line together with what comes just before them in the line?"""
    at = line.find(words)
    if not words or at < 0:
        return False
    with_before = line[max(0, at - 2):at + len(words)]
    return len(with_before) >= 3 and any(with_before in h for h in hearings)


def _both(found: list[list[tuple[str, str]]]) -> list[tuple[str, str]]:
    """The differences inside the line that at least two hearings have (2026-12-01: 「对啊，所以它是」 was said in
    the middle of a line, one hearing of two left it out, and it went out without a caption). Words said twice for
    emphasis (非常非常) are heard more or fewer times; that is no difference."""
    out = []
    for n, mine in enumerate(found):
        for said, got in mine:
            extra = got if len(got) > len(said) else said
            if _repeats(extra) or (said, got) in out:
                continue
            others = [x for k, other in enumerate(found) if k != n for x in other]
            if any(_alike(extra, y if len(y) > len(x) else x) for x, y in others):
                if not any(_alike(extra, y if len(y) > len(x) else x) for x, y in out):
                    out.append((said, got))
    return out


def _alike(a: str, b: str) -> bool:
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.6


def _repeats(text: str) -> bool:
    core = "".join(c for c in text if c not in FILLERS)
    return len(set(core)) <= 2


def torn_word(line: str, around: list, start: int, end: int) -> str:
    """A word cut in two by the start or the end of the line: its other half is said right there, without a pause."""
    from .words import one_word

    said = [(plain(w), a, b) for w, a, b in around if plain(w)]
    before = [x for x in said if (x[1] + x[2]) / 2 < start]
    after = [x for x in said if (x[1] + x[2]) / 2 > end]
    if before and line and before[-1][0][-1] == line[0]:
        before = []  # the recognizer's double of the line's own first character
    if before and line and start - before[-1][2] < RUNS_ON_MS and one_word(before[-1][0], line):
        return f"{before[-1][0]}|{line[:2]}"
    if after and line and after[0][1] - end < RUNS_ON_MS and one_word(line, after[0][0]):
        return f"{line[-2:]}|{after[0][0]}"
    return ""


def char_times(line: str, words: list) -> list[int]:
    """When each character of the line is said (ms), from the words of a hearing; [] when they don't fit."""
    said, chars = plain(line), []
    for w, a, b in words:
        w = plain(w)
        chars += [(ch, a + (b - a) * k / len(w)) for k, ch in enumerate(w)]
    heard = "".join(c for c, _ in chars)
    at: list = [None] * len(said)
    hit = 0
    for tag, a, b, c, d in SequenceMatcher(None, said, heard, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and b - a == d - c):
            hit += (b - a) if tag == "equal" else 0
            for k in range(b - a):
                at[a + k] = chars[c + k][1]
    if not said or hit < SURE * len(said) or at[0] is None:
        return []
    last = 0
    for k in range(len(at)):  # a character or two heard otherwise: between its neighbours
        if at[k] is None:
            nxt = next((m for m in range(k, len(at)) if at[m] is not None), None)
            at[k] = at[last] + (at[nxt] - at[last]) * (k - last) / (nxt - last) if nxt else at[last]
        else:
            last = k
    return [int(max(at[:k + 1])) for k in range(len(at))]


def _agree(found: list[str]) -> str:
    """The stray words, when enough hearings report some; the shortest report."""
    got = [x for x in found if x]
    return min(got, key=len) if len(got) >= VOTES else ""


def _has(heard: str, words: str) -> bool:
    """Are most of `words` in what was heard, in order? (The recognizer mishears a character or two.)"""
    blocks = SequenceMatcher(None, words, heard, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) * 2 >= len(words)


def dips(db, t0: int, lo: int, hi: int, step: int = 10, apart: int = 60, most: int = 4) -> list[int]:
    """The quietest moments (ms) between `lo` and `hi`, quietest first, at least `apart` ms from one another.
    `db`: level per `step` ms from `t0`."""
    marks = [(float(db[k]), t0 + k * step) for k in range(len(db)) if lo <= t0 + k * step <= hi]
    out: list[int] = []
    for _, t in sorted(marks):
        if all(abs(t - x) >= apart for x in out):
            out.append(t)
        if len(out) == most:
            break
    return out


NOBODY = 0.3  # the voice model's probability below which nobody is speaking


def loudness(x, rate: int, voice=None):
    """dB per 10 ms; where the voice model hears nobody, well below whatever music plays."""
    import numpy as np

    n = rate // 100
    y = x[:len(x) // n * n].reshape(-1, n)
    db = 10 * np.log10((y * y).mean(axis=1) + 1e-10)
    if voice is not None and len(voice):
        k = np.minimum(np.arange(len(db)) * 10 // 32, len(voice) - 1)
        # not a loud sound that is no voice (a clap, a hit on the table): a cut there is heard too
        db = np.where((np.asarray(voice)[k] < NOBODY) & (db < np.percentile(db, 80) - 8), db - 40, db)
    return db


def stops(db, t0: int, chunk: int = 1500) -> list[tuple[int, int]]:
    """Every silence (ms) in a long stretch: against how loudly she speaks in each 15 s of it."""
    out: list[tuple[int, int]] = []
    for k in range(0, len(db), chunk):
        part = [float(v) for v in db[k:k + chunk]]
        loud = sorted(part)[int(len(part) * 0.8)]
        for a, b in _runs(part, t0 + k * 10, loud - QUIET_BELOW_DB):
            if out and a - out[-1][1] <= 10:
                out[-1] = (out[-1][0], b)
            else:
                out.append((a, b))
    return out


def phrases(lines: list, silent: list[tuple[int, int]], shortest: int = 2) -> list:
    """The clauses split at every real stop inside them: the units an editor cuts with (docs/EDIT_STUDY.md). A stop
    belongs before the first word said from it on; never inside a word."""
    from .words import one_word

    out = []
    for c in lines:
        words, cut = list(c.words or []), set()
        for a, b in silent:
            if a < c.start_ms or b > c.end_ms + 100:
                continue
            k = next((k for k, w in enumerate(words) if w.start_ms >= a - 120), None)
            if not k or words[k].start_ms > b + 250:
                continue
            left, right = "".join(w.w for w in words[:k]), "".join(w.w for w in words[k:])
            if len(plain(left)) >= shortest and len(plain(right)) >= shortest and not one_word(plain(left), plain(right)):
                cut.add(k)
        edges = [0, *sorted(cut), len(words)] if words else []
        parts = [words[x:y] for x, y in zip(edges, edges[1:], strict=False)] if len(edges) > 2 else []
        if not parts or any(len(plain("".join(w.w for w in p))) < shortest for p in parts):
            out.append(c)
            continue
        for n, p in enumerate(parts):
            out.append(c.model_copy(update={
                "text": "".join(w.w for w in p), "words": p, "start_ms": c.start_ms if n == 0 else p[0].start_ms,
                "end_ms": c.end_ms if n == len(parts) - 1 else max(p[-1].end_ms, p[0].start_ms + 1)}))
    return [c.model_copy(update={"i": n}) for n, c in enumerate(out)]


def clean_clauses(lines: list, silent: list[tuple[int, int]]) -> tuple[set[int], set[int]]:
    """(clauses a quote may start at, clauses it may end at): she stops right before, right after. `lines`: i,
    start_ms, end_ms in order. The recognizer's times are off by up to 200-300 ms."""
    starts, ends = set(), set()
    for n, c in enumerate(lines):
        prev, nxt = lines[n - 1] if n else None, lines[n + 1] if n + 1 < len(lines) else None
        lo = max(c.start_ms - 350, prev.end_ms - 200) if prev else c.start_ms - 350
        if any(a < c.start_ms + 220 and b > lo for a, b in silent):
            starts.add(c.i)
        hi = min(c.end_ms + 450, nxt.start_ms + 220) if nxt else c.end_ms + 450
        if any(a < hi and b > c.end_ms - 200 for a, b in silent):
            ends.add(c.i)
    return starts, ends


def _levels(level, a: int, b: int, start: int, end: int):
    """(dB per 10 ms from a to b, the level below which it is silence): against how loudly the line is said."""
    line = sorted(float(x) for x in level(start, end))
    loud = line[int(len(line) * 0.8)] if line else 0.0
    return [float(x) for x in level(a, b)], loud - QUIET_BELOW_DB


def in_silence(level, at: int, start: int, end: int) -> bool:
    """Is there silence around this moment, at least SILENT_MS of it?"""
    a = max(0, at - 150)
    db, quiet = _levels(level, a, at + 150, start, end)
    return any(x <= at <= y for x, y in _runs(db, a, quiet))


def _runs(db: list, t0: int, quiet: float) -> list[tuple[int, int]]:
    out, run = [], None
    for k, x in enumerate([*db, 1e9]):
        if x < quiet and run is None:
            run = k
        elif x >= quiet and run is not None:
            if (k - run) * 10 >= SILENT_MS:
                out.append((t0 + run * 10, t0 + k * 10))
            run = None
    return out


def silences(level, edge: str, about: float, at: int, start: int, end: int, most: int = 3) -> list[int]:
    """Moments of silence to cut at, the likeliest first: for an end, just after a silence begins, nearest to where
    the last word is said to end; for a start, just before one ends."""
    a = max(0, int(min(about, at)) - 450)
    db, quiet = _levels(level, a, int(max(about, at)) + 450, start, end)
    found = []
    for x, y in _runs(db, a, quiet):
        room = min(90, (y - x) // 2)
        found.append((abs(x - about), x + room) if edge == "end" else (abs(y - about), y - room))
    return [t for d, t in sorted(found) if d <= 450][:most]


def fix(start: int, end: int, listen, level, listen_many=None) -> dict:
    """The cut (start, end) that sounds like its line, and what was found. `listen(start, end)` → Verdict;
    `level(a, b)` → dB per 10 ms. A new cut is taken only if, listened to again, that edge is right and
    nothing else got worse. `listen_many([(start, end), …])`: several cuts heard together."""
    many = listen_many or (lambda cuts: (listen(*c) for c in cuts))
    was, now = (start, end), listen(start, end)
    if not now.known:
        return {"start": start, "end": end, "status": "unsure", "note": "没听清这一句，没有核对", "heard": now.heard}

    def good(new, edge: str) -> bool:
        if not new.known or new.best.match < now.best.match - 0.03 or len(new.inside) > len(now.inside):
            return False
        if edge == "start":
            return new.start_ok and (new.end_ok or not now.end_ok)
        return new.end_ok and (new.start_ok or not now.start_ok)

    if not now.start_ok:
        if now.stray_start:
            t = now.t_start if now.t_start is not None and now.t_start > start else start + 130 * len(now.stray_start)
            lo, hi = start + 20, int(t) + 160
        elif now.t_start is not None and now.t_start < start:  # where the words around say it starts
            lo, hi = max(0, int(now.t_start) - 200), min(start - 20, int(now.t_start) + 60)
        else:
            lo, hi = max(0, start - 700), start - 40
        cuts = [(a, end) for a in dips(level(lo, hi), lo, lo, hi, most=3)]
        for (a, _), new in zip(cuts, many(cuts)):  # noqa: B905  (heard one by one, it stops at the first good one)
            if good(new, "start"):
                start, now = a, new
                break
    if not now.end_ok:
        if now.stray_end:
            t = now.t_end if now.t_end is not None and now.t_end < end else end - 130 * len(now.stray_end)
            lo, hi = int(t) - 100, end - 20
        elif now.t_end is not None and now.t_end > end:
            lo, hi = max(end + 20, int(now.t_end) - 40), int(now.t_end) + 250
        else:
            lo, hi = end + 40, end + 700
        cuts = [(start, b) for b in dips(level(lo, hi), lo, lo, hi, most=3)]
        for (_, b), new in zip(cuts, many(cuts)):  # noqa: B905
            if good(new, "end"):
                end, now = b, new
                break
    # whatever was heard, a cut lies in silence: the recognizer guesses a word from half a syllable (「超级超级久」
    # cut through the 久, heard whole by four hearings of five; 2026-12-01)
    loud = []
    for edge, word in (("start", "开头"), ("end", "结尾")):
        at = start if edge == "start" else end
        if in_silence(level, at, start, end):
            continue
        about = now.t_start if edge == "start" else now.t_end
        cuts = [(t, end) if edge == "start" else (start, t) for t in silences(level, edge, about or at, at, start, end)]
        for cut, new in zip(cuts, many(cuts)):  # noqa: B905
            if good(new, edge):
                (start, end), now = cut, new
                break
        else:
            loud.append(word)
    note = "；".join(x for x in (now.note(), *(f"{w}没有停顿，会切在字上" for w in loud)) if x)
    status = "bad" if not now.ok or loud else "ok" if (start, end) == was else "fixed"
    return {"start": start, "end": end, "status": status, "note": note, "heard": now.heard}
